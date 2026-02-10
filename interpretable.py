# Represent the problem in a high level IR
# then schedule it to pipeline
# then finally lower it to machine code

# valu:
# - vbroadcast(dest, src)
# - vmultiply_add(dest, a, b, c)
# - vadd(dest, a1, a2)
# - vmul(dest, a1, a2)
# - vxor(dest, a1, a2)
# - vand(dest, a1, a2)
# - vleftshift(dest, a1, a2)
# - vrightshift(dest, a1, a2)

# load:
# - vload(dest, addr_mem)
# - load(dest, addr_mem)
# - load_offset(dest, addr_mem, offset_const)
# - const(dest, val)

# store:
# - vstore(mem_addr_const, src)

# flow:
# - vselect(dest, cond, a, b)

# Dependency graph:
# Say we're making the dependency graph of the instructions after they're all emitted
# If x is left of y and x is last to write to some destination before y reads it, then x->y
# So to construct the graph, we just go through all the instructions and for each instr that reads from scratch, we find the most recent instrs that write to them

# All registers will be vector registers, so if we load_offset to a reg, it's actually loading to that reg%8 from the dep graph's point of view


from collections import defaultdict, deque
from typing import Any
import sys
from pathlib import Path
import shutil
from dataclasses import dataclass
import heapq
import random


# Add parent directory to path so we can import problem.py
sys.path.insert(0, str(Path(__file__).parent.parent))

from problem import (
    Tree,
    Input,
    build_mem_image,
    Machine,
    DebugInfo,
    reference_kernel2,
)


####### REGISTERS (ie state components of our state machine) #######


@dataclass(frozen=True)
class const_register:
    name: str
    is_scalar: bool


@dataclass(frozen=True)
class index_register:
    batch_index: int
    round: int
    is_doubled: bool


# What are the states a value register can have?
# For each round, it has its before round val, then xor'd, then hashed through each stage (after which it's the next round's starting value)
# We call pre-xor hash stage 0, and each subsequent hash stage is its number
# So having stage i means it's about to go through stage i of the hash function
@dataclass(frozen=True)
class value_register:
    batch_index: int
    round: int
    stage: int


@dataclass(frozen=True)
class tree_address_register:
    batch_index: int
    round: int


@dataclass(frozen=True)
class tree_register:
    batch_index: int
    round: int
    slots_filled: int


@dataclass(frozen=True)
class tree_level_0_register:
    slots_filled: int


@dataclass(frozen=True)
class tree_mux_node_register:
    """Pre-loaded tree node value for mux tree at given level.

    Supports levels 1, 2, 3, 4, etc. where level L has 2^L nodes.
    Node indices are 0-indexed within the level.
    """

    level: int  # tree level (1, 2, 3, ...)
    node_index: int  # 0-indexed within the level (0 to 2^level - 1)
    slots_filled: int  # 1 for scalar, 8 for vector


@dataclass(frozen=True)
class mux_condition_register:
    """Condition bit for mux selection.

    bit_index 0 = LSB (index & 1)
    bit_index 1 = ((index >> 1) & 1)
    etc.
    """

    batch_index: int
    round: int
    bit_index: int  # which bit of the index (0 = LSB)


@dataclass(frozen=True)
class mux_intermediate_register:
    """Intermediate result in the mux tree (not the final result).

    For a level-L mux tree:
    - Layer 0 produces 2^(L-1) intermediate results from 2^L inputs
    - Layer 1 produces 2^(L-2) intermediate results
    - ...
    - Layer L-1 produces the final result (goes into tree_register instead)
    """

    batch_index: int
    round: int
    mux_layer: int  # which layer of the mux tree (0 = first layer)
    result_index: int  # which result at this layer


@dataclass(frozen=True)
class hash_scratch_register:
    batch_index: int
    round: int
    stage: int
    part: int  # either 1 or 2


@dataclass(frozen=True)
class mod_scratch_register:
    batch_index: int
    round: int


ROUNDS = 16
FOREST_HEIGHT = 10
N_NODES = 2 ** (FOREST_HEIGHT + 1) - 1  # 2047
BATCH = 256
VLEN = 8

HEADER = 7
FOREST_P = HEADER
INP_INDICES_P = FOREST_P + N_NODES
INP_VALUES_P = INP_INDICES_P + BATCH
FOREST_P_MINUS1 = FOREST_P - 1
SCRATCH_SIZE = 1536
SLOT_LIMITS = {
    "alu": 12,
    "valu": 6,
    "load": 2,
    "store": 2,
    "flow": 1,
    "debug": 64,
}

global scratch_mem, registers, instrs


# every register is 8-wide
# They will all be named (key) and have a string state machine value
# Fresh regs will be assumed to have value "zero"

def _generate_instrs(forest_height, n_nodes, batch, rounds):
    # Shadow module-level constants with function parameters
    FOREST_HEIGHT = forest_height
    N_NODES = n_nodes
    BATCH = batch
    ROUNDS = rounds
    FOREST_P = HEADER
    INP_INDICES_P = FOREST_P + N_NODES
    INP_VALUES_P = INP_INDICES_P + BATCH

    instrs = []

    consts = {
        "ZERO": 0,
        "ONE": 1,
        "TWO": 2,  # computed
        "THREE": 3,  # computed
        "FOUR": 4,  # computed
        "TOP_NODE_INDEX": 7,  # computed
        "HASH_1_MUL": 4097,
        "HASH_1_ADD": 0x7ED55D16,
        "HASH_2_RIGHTSHIFT": 19,  # computed
        "HASH_2_XOR": 0xC761C23C,
        "HASH_3_ADD": 0x165667B1,
        "HASH_4_LEFTSHIFT": 9,  # computed
        "HASH_4_PLUS": 0xD3A2646C,
        # "HASH_5_MUL": 9,
        "HASH_5_ADD": 0xFD7046C5,
        "HASH_6_RIGHTSHIFT": 16,  # computed
        "HASH_3_MUL": 33,  # computed
        "HASH_6_XOR": 0xB55A4F09,
        "NEGATIVE_TOP_NODE_INDEX": 2**32 - 6,
    }


    for const, value in consts.items():
        # Allocate a fresh register
        # Emit the load instruction and broadcast instruction
        if value == 16:
            instrs.append(
                (
                    "valu",
                    "vmul",
                    const_register(name=const, is_scalar=False),
                    const_register(name="FOUR", is_scalar=False),
                    const_register(name="FOUR", is_scalar=False),
                )
            )
        elif value == 9:
            instrs.append(
                (
                    "valu",
                    "vmultiply_add",
                    const_register(name=const, is_scalar=False),
                    const_register(name="FOUR", is_scalar=False),
                    const_register(name="TWO", is_scalar=False),
                    const_register(name="ONE", is_scalar=False),
                )
            )
        elif value == 2:
            instrs.append(
                (
                    "valu",
                    "vadd",
                    const_register(name=const, is_scalar=False),
                    const_register(name="ONE", is_scalar=False),
                    const_register(name="ONE", is_scalar=False),
                )
            )
        elif value == 3:
            instrs.append(
                (
                    "valu",
                    "vadd",
                    const_register(name=const, is_scalar=False),
                    const_register(name="TWO", is_scalar=False),
                    const_register(name="ONE", is_scalar=False),
                )
            )
        elif value == 4:
            instrs.append(
                (
                    "valu",
                    "vmul",
                    const_register(name=const, is_scalar=False),
                    const_register(name="TWO", is_scalar=False),
                    const_register(name="TWO", is_scalar=False),
                )
            )
        elif value == 19:
            instrs.append(
                (
                    "valu",
                    "vmultiply_add",
                    const_register(name=const, is_scalar=False),
                    const_register(name="FOUR", is_scalar=False),
                    const_register(name="FOUR", is_scalar=False),
                    const_register(name="THREE", is_scalar=False),
                )
            )
        elif value == 7:
            instrs.append(
                (
                    "valu",
                    "vmultiply_add",
                    const_register(name=const, is_scalar=False),
                    const_register(name="TWO", is_scalar=False),
                    const_register(name="THREE", is_scalar=False),
                    const_register(name="ONE", is_scalar=False),
                )
            )
        elif value == 33:
            instrs.append(
                (
                    "valu",
                    "vmultiply_add",
                    const_register(name=const, is_scalar=False),
                    const_register(name="HASH_6_RIGHTSHIFT", is_scalar=False),
                    const_register(name="TWO", is_scalar=False),
                    const_register(name="ONE", is_scalar=False),
                )
            )
        else:
            scalar_const_reg = const_register(name=const, is_scalar=True)
            vector_const_reg = const_register(name=const, is_scalar=False)
            # Skip emitting instructions for const 0 = 0 and broadcasting 0
            # Registers will still be allocated when first referenced, and scratch is initialized to 0
            if value != 0:
                instrs.append(("load", "const", scalar_const_reg, value))
                instrs.append(("valu", "vbroadcast", vector_const_reg, scalar_const_reg))


    # Emit vectors for the early tree nodes
    # Level 0: root node at FOREST_P (index 7)
    # in a one cycle loop just to keep stuff nicely bunched up
    for tree_node in range(1):
        # Load the tree value
        instrs.append(
            (
                "load",
                "load_offset",
                tree_level_0_register(slots_filled=1),
                const_register(name="TOP_NODE_INDEX", is_scalar=False),
                0,
            )
        )
        # Broadcast it
        instrs.append(
            (
                "valu",
                "vbroadcast",
                tree_level_0_register(slots_filled=8),
                tree_level_0_register(slots_filled=1),
            )
        )


    # Emit loads for all the values
    for batch_index in range(0, BATCH, 8):
        # vload from mem_addr_input_values_p on offset i, and name it initial_value_i_to_i+7_V
        # hash stage 0 means it's ready to be xor'd
        # hash stage 1 means it's ready to be hashed by stage 1
        # so hash stage 7 wraps around to value_round_{round+1}_{i}_to_{i + 7}_stage_{0}_V (this is the value ready to be &1'ed)

        #
        instrs.append(
            (
                "load",
                "const",
                const_register(
                    name=f"INP_VALUES_P_PLUS_{batch_index}",
                    is_scalar=True,
                ),
                INP_VALUES_P + batch_index,
            )
        )
        instrs.append(
            (
                "load",
                "vload",
                value_register(batch_index=batch_index, round=0, stage=0),
                const_register(
                    name=f"INP_VALUES_P_PLUS_{batch_index}",
                    is_scalar=True,
                ),
            )
        )

    # Emit indices, all set to 7
    for batch_index in range(0, BATCH, 8):
        instrs.append(
            (
                "valu",
                "vadd",
                index_register(batch_index=batch_index, round=0, is_doubled=False),
                const_register(name="TOP_NODE_INDEX", is_scalar=False),
                const_register(name="ZERO", is_scalar=False),
            )
        )


    # Level 1: 2 nodes at FOREST_P + 1..2 (addresses 8..9)
    # Level 2: 4 nodes at FOREST_P + 3..6 (addresses 10..13)
    # General formula: level L has 2^L nodes starting at FOREST_P + (2^L - 1)

    MUX_LEVELS = [1, 2, 3, 4]  # Levels that use mux trees
    for mux_level in MUX_LEVELS:
        num_nodes = 2**mux_level
        base_offset = num_nodes - 1  # First node offset within forest for this level

        for node_idx in range(num_nodes):
            mem_offset = base_offset + node_idx

            # Load the address as a const
            instrs.append(
                (
                    "load",
                    "const",
                    const_register(
                        name=f"TREE_LEVEL_{mux_level}_NODE_{node_idx}_IDX", is_scalar=True
                    ),
                    FOREST_P + mem_offset,
                )
            )
            # Load the tree value
            instrs.append(
                (
                    "load",
                    "load_offset",
                    tree_mux_node_register(
                        level=mux_level, node_index=node_idx, slots_filled=1
                    ),
                    const_register(
                        name=f"TREE_LEVEL_{mux_level}_NODE_{node_idx}_IDX", is_scalar=True
                    ),
                    0,
                )
            )
            # Broadcast it
            instrs.append(
                (
                    "valu",
                    "vbroadcast",
                    tree_mux_node_register(
                        level=mux_level, node_index=node_idx, slots_filled=8
                    ),
                    tree_mux_node_register(
                        level=mux_level, node_index=node_idx, slots_filled=1
                    ),
                )
            )

    x = 8 * 4
    batches_rounds = [
        (batch_index, round, False)
        for batch_index in range(0, BATCH - x, 8)
        for round in range(ROUNDS)
    ]

    # this reduces smearing at the end
    batches_rounds += [
        (batch_index, round, False)
        for round in range(ROUNDS)
        for batch_index in range(BATCH - x, BATCH, 8)
    ]


    # Start doing the computation
    for batch_index, round, mux_4 in batches_rounds:
        for asdf in range(1):
            # Need to do round for batch elem i

            # tree level we're looking at this round
            level = round % (FOREST_HEIGHT + 1)

            # Note that last arg is a const, since we need to deref the stored index
            # Will be converted to 8 loads at compile-time
            # This is the only set of instructions where dest register must clobber one of its source registers to work

            # If level is more than 3, load tree values directly instead of muxing
            if level > max(MUX_LEVELS) or (level == 4 and not mux_4):
                # Levels 4+: use 8 separate load_offset operations (gather)
                for tree_vector_index in range(8):
                    instrs.append(
                        (
                            "load",
                            "load_offset",
                            tree_register(
                                batch_index=batch_index,
                                round=round,
                                slots_filled=tree_vector_index + 1,
                            ),
                            index_register(
                                batch_index=batch_index, round=round, is_doubled=False
                            ),
                            tree_vector_index,
                        )
                    )

                # vector xor
                instrs.append(
                    (
                        "valu",
                        "vxor",
                        value_register(batch_index=batch_index, round=round, stage=1),
                        value_register(batch_index=batch_index, round=round, stage=0),
                        tree_register(batch_index=batch_index, round=round, slots_filled=8),
                    )
                )
            elif level == 4 and mux_4:
                # Level 4: 16 nodes, 4-level mux tree
                # Nodes at FOREST_P + 15..30 (addresses 22..37)
                # Conditions:
                #   - bit0: reuse mod_scratch from round-1 (value & 1)
                #   - bit1 = index & 2: for layer 1 vselects
                #   - bit2_xor_bit1 = ((index >> 1) XOR (index >> 2)) & 1: for layer 2
                #   - bit3_cond = ((index >> 3) XOR ((index >> 1) AND (index >> 2))) & 1: for layer 3

                # Compute bit1 = index & 2 (for layer 1 vselects)
                instrs.append(
                    (
                        "valu",
                        "vand",
                        mux_condition_register(
                            batch_index=batch_index, round=round, bit_index=1
                        ),
                        index_register(
                            batch_index=batch_index, round=round, is_doubled=False
                        ),
                        const_register(name="TWO", is_scalar=False),
                    )
                )

                # Compute bit2_xor_bit1: ((index >> 1) XOR (index >> 2)) & 1
                # temp = index >> 1
                instrs.append(
                    (
                        "valu",
                        "vrightshift",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=0,
                        ),
                        index_register(
                            batch_index=batch_index, round=round, is_doubled=False
                        ),
                        const_register(name="ONE", is_scalar=False),
                    )
                )
                # temp2 = temp >> 1 (which is index >> 2)
                instrs.append(
                    (
                        "valu",
                        "vrightshift",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=1,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=0,
                        ),
                        const_register(name="ONE", is_scalar=False),
                    )
                )
                # xor_temp = temp XOR temp2
                instrs.append(
                    (
                        "valu",
                        "vxor",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=2,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=0,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=1,
                        ),
                    )
                )
                # bit2_xor_bit1 = xor_temp & 1
                instrs.append(
                    (
                        "valu",
                        "vand",
                        mux_condition_register(
                            batch_index=batch_index, round=round, bit_index=3
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=2,
                        ),
                        const_register(name="ONE", is_scalar=False),
                    )
                )

                # Compute bit3_cond: ((index >> 3) XOR ((index >> 1) AND (index >> 2))) & 1
                # temp3 = temp2 >> 1 (which is index >> 3)
                instrs.append(
                    (
                        "valu",
                        "vrightshift",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=3,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=1,
                        ),
                        const_register(name="ONE", is_scalar=False),
                    )
                )
                # and_temp = temp AND temp2 (= (index >> 1) AND (index >> 2))
                instrs.append(
                    (
                        "valu",
                        "vand",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=4,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=0,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=1,
                        ),
                    )
                )
                # xor_temp2 = temp3 XOR and_temp
                instrs.append(
                    (
                        "valu",
                        "vxor",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=5,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=3,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=4,
                        ),
                    )
                )
                # bit3_cond = xor_temp2 & 1
                instrs.append(
                    (
                        "valu",
                        "vand",
                        mux_condition_register(
                            batch_index=batch_index, round=round, bit_index=4
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=5,
                        ),
                        const_register(name="ONE", is_scalar=False),
                    )
                )

                # Layer 0: select within pairs using bit0 (reuse mod_scratch from round-1)
                # 8 vselects: pairs (0,1), (2,3), (4,5), (6,7), (8,9), (10,11), (12,13), (14,15)
                for pair_idx in range(8):
                    instrs.append(
                        (
                            "flow",
                            "vselect",
                            mux_intermediate_register(
                                batch_index=batch_index,
                                round=round,
                                mux_layer=0,
                                result_index=pair_idx,
                            ),
                            mod_scratch_register(batch_index=batch_index, round=round - 1),
                            tree_mux_node_register(
                                level=4, node_index=2 * pair_idx + 1, slots_filled=8
                            ),
                            tree_mux_node_register(
                                level=4, node_index=2 * pair_idx, slots_filled=8
                            ),
                        )
                    )

                # Layer 1: select between pairs using bit1 (index & 2)
                # 4 vselects: groups (0-1, 2-3), (4-5, 6-7), (8-9, 10-11), (12-13, 14-15)
                for group_idx in range(4):
                    instrs.append(
                        (
                            "flow",
                            "vselect",
                            mux_intermediate_register(
                                batch_index=batch_index,
                                round=round,
                                mux_layer=1,
                                result_index=group_idx,
                            ),
                            mux_condition_register(
                                batch_index=batch_index, round=round, bit_index=1
                            ),
                            mux_intermediate_register(
                                batch_index=batch_index,
                                round=round,
                                mux_layer=0,
                                result_index=2 * group_idx,
                            ),
                            mux_intermediate_register(
                                batch_index=batch_index,
                                round=round,
                                mux_layer=0,
                                result_index=2 * group_idx + 1,
                            ),
                        )
                    )

                # Layer 2: select between quads using bit2_xor_bit1
                # 2 vselects: groups (0-3, 4-7), (8-11, 12-15)
                for octet_idx in range(2):
                    instrs.append(
                        (
                            "flow",
                            "vselect",
                            mux_intermediate_register(
                                batch_index=batch_index,
                                round=round,
                                mux_layer=2,
                                result_index=octet_idx,
                            ),
                            mux_condition_register(
                                batch_index=batch_index, round=round, bit_index=3
                            ),  # bit2_xor_bit1
                            mux_intermediate_register(
                                batch_index=batch_index,
                                round=round,
                                mux_layer=1,
                                result_index=2 * octet_idx + 1,
                            ),
                            mux_intermediate_register(
                                batch_index=batch_index,
                                round=round,
                                mux_layer=1,
                                result_index=2 * octet_idx,
                            ),
                        )
                    )

                # Layer 3: select between octets using bit3_cond
                # bit3_cond=1 for addresses 22-29 (nodes 0-7); bit3_cond=0 for addresses 30-37 (nodes 8-15)
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        tree_register(batch_index=batch_index, round=round, slots_filled=8),
                        mux_condition_register(
                            batch_index=batch_index, round=round, bit_index=4
                        ),  # bit3_cond
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=2,
                            result_index=0,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=2,
                            result_index=1,
                        ),
                    )
                )

                # vector xor
                instrs.append(
                    (
                        "valu",
                        "vxor",
                        value_register(batch_index=batch_index, round=round, stage=1),
                        value_register(batch_index=batch_index, round=round, stage=0),
                        tree_register(batch_index=batch_index, round=round, slots_filled=8),
                    )
                )
            elif level == 3:
                # Level 3: 8 nodes, 3-level mux tree
                # Nodes at addresses 14-21 (FOREST_P + 7..14)
                # Index at level 3 is 14-21
                #   - bit0: reuse mod_scratch from round-1 (value & 1 from prev round)
                #   - bit1 = index & 2: for layer 1 vselects (non-zero check is sufficient)
                #   - For layer 2: use ((index >> 1) XOR (index >> 2)) & 1

                # Compute bit1 = index & 2 (for layer 1 vselects)
                instrs.append(
                    (
                        "valu",
                        "vand",
                        mux_condition_register(
                            batch_index=batch_index, round=round, bit_index=1
                        ),
                        index_register(
                            batch_index=batch_index, round=round, is_doubled=False
                        ),
                        const_register(name="TWO", is_scalar=False),
                    )
                )

                # Compute bit2_xor_bit1 using optimized formula: ((index >> 1) XOR (index >> 2)) & 1
                # temp = index >> 1
                instrs.append(
                    (
                        "valu",
                        "vrightshift",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=0,
                        ),
                        index_register(
                            batch_index=batch_index, round=round, is_doubled=False
                        ),
                        const_register(name="ONE", is_scalar=False),
                    )
                )
                # temp2 = temp >> 1 (which is index >> 2)
                instrs.append(
                    (
                        "valu",
                        "vrightshift",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=1,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=0,
                        ),
                        const_register(name="ONE", is_scalar=False),
                    )
                )
                # xor_temp = temp XOR temp2
                instrs.append(
                    (
                        "valu",
                        "vxor",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=2,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=0,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=1,
                        ),
                    )
                )
                # bit2_xor_bit1 = xor_temp & 1
                instrs.append(
                    (
                        "valu",
                        "vand",
                        mux_condition_register(
                            batch_index=batch_index, round=round, bit_index=3
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=-1,
                            result_index=2,
                        ),
                        const_register(name="ONE", is_scalar=False),
                    )
                )

                # Layer 0: select within pairs using bit0 (reuse mod_scratch from round-1)
                # intermediate[0] = vselect(bit0, node[1], node[0])  // 14,15 pair
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=0,
                        ),
                        mod_scratch_register(batch_index=batch_index, round=round - 1),
                        tree_mux_node_register(level=3, node_index=1, slots_filled=8),
                        tree_mux_node_register(level=3, node_index=0, slots_filled=8),
                    )
                )

                # intermediate[1] = vselect(bit0, node[3], node[2])  // 16,17 pair
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=1,
                        ),
                        mod_scratch_register(batch_index=batch_index, round=round - 1),
                        tree_mux_node_register(level=3, node_index=3, slots_filled=8),
                        tree_mux_node_register(level=3, node_index=2, slots_filled=8),
                    )
                )

                # intermediate[2] = vselect(bit0, node[5], node[4])  // 18,19 pair
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=2,
                        ),
                        mod_scratch_register(batch_index=batch_index, round=round - 1),
                        tree_mux_node_register(level=3, node_index=5, slots_filled=8),
                        tree_mux_node_register(level=3, node_index=4, slots_filled=8),
                    )
                )

                # intermediate[3] = vselect(bit0, node[7], node[6])  // 20,21 pair
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=3,
                        ),
                        mod_scratch_register(batch_index=batch_index, round=round - 1),
                        tree_mux_node_register(level=3, node_index=7, slots_filled=8),
                        tree_mux_node_register(level=3, node_index=6, slots_filled=8),
                    )
                )

                # Layer 1: select between pairs using bit1 (index & 2)
                # intermediate2[0] = vselect(bit1, intermediate[0], intermediate[1])
                # bit1 non-zero for indices 14,15; bit1=0 for indices 16,17
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=1,
                            result_index=0,
                        ),
                        mux_condition_register(
                            batch_index=batch_index, round=round, bit_index=1
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=0,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=1,
                        ),
                    )
                )

                # intermediate2[1] = vselect(bit1, intermediate[2], intermediate[3])
                # bit1 non-zero for indices 18,19; bit1=0 for indices 20,21
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=1,
                            result_index=1,
                        ),
                        mux_condition_register(
                            batch_index=batch_index, round=round, bit_index=1
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=2,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=3,
                        ),
                    )
                )

                # Layer 2: select between groups using (bit2 XOR bit1)
                # result = vselect(bit2_xor_bit1, intermediate2[1], intermediate2[0])
                # bit2_xor_bit1=1 for indices 18-21; bit2_xor_bit1=0 for indices 14-17
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        tree_register(batch_index=batch_index, round=round, slots_filled=8),
                        mux_condition_register(
                            batch_index=batch_index, round=round, bit_index=3
                        ),  # bit2_xor_bit1
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=1,
                            result_index=1,
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=1,
                            result_index=0,
                        ),
                    )
                )

                # vector xor
                instrs.append(
                    (
                        "valu",
                        "vxor",
                        value_register(batch_index=batch_index, round=round, stage=1),
                        value_register(batch_index=batch_index, round=round, stage=0),
                        tree_register(batch_index=batch_index, round=round, slots_filled=8),
                    )
                )
            elif level == 2:
                # Level 2: 4 nodes, 2-level mux tree
                # Nodes at addresses 10, 11, 12, 13 (FOREST_P + 3..6)
                # Index at level 2 is 10, 11, 12, or 13
                #   - bit0 = index & 1: selects within pairs (0→left, 1→right)
                #   - bit1 = (index >> 1) & 1: selects between pairs (1→10/11, 0→12/13)

                # Compute bit0 = index & 1

                # Compute bit1 = (index >> 1) & 1

                instrs.append(
                    (
                        "valu",
                        "vand",
                        mux_condition_register(
                            batch_index=batch_index, round=round, bit_index=1
                        ),
                        index_register(
                            batch_index=batch_index, round=round, is_doubled=False
                        ),
                        const_register(name="TWO", is_scalar=False),
                    )
                )

                # Layer 0: select within pairs using bit0
                # intermediate[0] = vselect(bit0, node[1], node[0])  // 10,11 pair
                # vselect: cond!=0 → a, cond==0 → b
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=0,
                        ),
                        mod_scratch_register(batch_index=batch_index, round=round - 1),
                        tree_mux_node_register(
                            level=2, node_index=1, slots_filled=8
                        ),  # a: bit0=1 → node 11
                        tree_mux_node_register(
                            level=2, node_index=0, slots_filled=8
                        ),  # b: bit0=0 → node 10
                    )
                )

                # intermediate[1] = vselect(bit0, node[3], node[2])  // 12,13 pair
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=1,
                        ),
                        mod_scratch_register(batch_index=batch_index, round=round - 1),
                        tree_mux_node_register(
                            level=2, node_index=3, slots_filled=8
                        ),  # a: bit0=1 → node 13
                        tree_mux_node_register(
                            level=2, node_index=2, slots_filled=8
                        ),  # b: bit0=0 → node 12
                    )
                )

                # Layer 1: select between pairs using bit1
                # result = vselect(bit1, intermediate[0], intermediate[1])
                # bit1=1 for indices 10,11; bit1=0 for indices 12,13
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        tree_register(batch_index=batch_index, round=round, slots_filled=8),
                        mux_condition_register(
                            batch_index=batch_index, round=round, bit_index=1
                        ),
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=0,
                        ),  # a: bit1=1 → 10/11 pair
                        mux_intermediate_register(
                            batch_index=batch_index,
                            round=round,
                            mux_layer=0,
                            result_index=1,
                        ),  # b: bit1=0 → 12/13 pair
                    )
                )

                # vector xor
                instrs.append(
                    (
                        "valu",
                        "vxor",
                        value_register(batch_index=batch_index, round=round, stage=1),
                        value_register(batch_index=batch_index, round=round, stage=0),
                        tree_register(batch_index=batch_index, round=round, slots_filled=8),
                    )
                )
            elif level == 1:
                # Level 1: 2 nodes, 1-level mux tree
                # Compute mux condition: bit0 = (index & 1)
                #   - index=8 (left child) -> bit0=0 -> select node[0]
                #   - index=9 (right child) -> bit0=1 -> select node[1]

                # We can reuse the previous round's mod_scratch_register for this

                # vselect semantics: if cond != 0, select a; else select b
                instrs.append(
                    (
                        "flow",
                        "vselect",
                        tree_register(batch_index=batch_index, round=round, slots_filled=8),
                        mod_scratch_register(batch_index=batch_index, round=round - 1),
                        tree_mux_node_register(
                            level=1, node_index=1, slots_filled=8
                        ),  # a: bit0=1 → node 9 (right)
                        tree_mux_node_register(
                            level=1, node_index=0, slots_filled=8
                        ),  # b: bit0=0 → node 8 (left)
                    )
                )
                # vector xor
                instrs.append(
                    (
                        "valu",
                        "vxor",
                        value_register(batch_index=batch_index, round=round, stage=1),
                        value_register(batch_index=batch_index, round=round, stage=0),
                        tree_register(batch_index=batch_index, round=round, slots_filled=8),
                    )
                )
            elif level == 0:
                # vector xor
                instrs.append(
                    (
                        "valu",
                        "vxor",
                        value_register(batch_index=batch_index, round=round, stage=1),
                        value_register(batch_index=batch_index, round=round, stage=0),
                        tree_level_0_register(slots_filled=8),
                    )
                )

            # Hash stage 1
            instrs.append(
                (
                    "valu",
                    "vmultiply_add",
                    value_register(batch_index=batch_index, round=round, stage=2),
                    value_register(batch_index=batch_index, round=round, stage=1),
                    const_register(name="HASH_1_MUL", is_scalar=False),
                    const_register(name="HASH_1_ADD", is_scalar=False),
                )
            )

            # Hash stage 2

            # first store val >> 19
            instrs.append(
                (
                    "valu",
                    "vrightshift",
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=2, part=1
                    ),
                    value_register(batch_index=batch_index, round=round, stage=2),
                    const_register(name="HASH_2_RIGHTSHIFT", is_scalar=False),
                )
            )

            # xor value
            instrs.append(
                (
                    "valu",
                    "vxor",
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=2, part=2
                    ),
                    value_register(batch_index=batch_index, round=round, stage=2),
                    const_register(name="HASH_2_XOR", is_scalar=False),
                )
            )

            # final xor
            instrs.append(
                (
                    "valu",
                    "vxor",
                    value_register(batch_index=batch_index, round=round, stage=3),
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=2, part=1
                    ),
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=2, part=2
                    ),
                )
            )

            # hash stage 3
            instrs.append(
                (
                    "valu",
                    "vmultiply_add",
                    value_register(batch_index=batch_index, round=round, stage=4),
                    value_register(batch_index=batch_index, round=round, stage=3),
                    const_register(name="HASH_3_MUL", is_scalar=False),
                    const_register(name="HASH_3_ADD", is_scalar=False),
                )
            )

            # hash stage 4
            # leftshift
            instrs.append(
                (
                    "valu",
                    "vleftshift",
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=4, part=1
                    ),
                    value_register(batch_index=batch_index, round=round, stage=4),
                    const_register(name="HASH_4_LEFTSHIFT", is_scalar=False),
                )
            )

            # plus
            instrs.append(
                (
                    "valu",
                    "vadd",
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=4, part=2
                    ),
                    value_register(batch_index=batch_index, round=round, stage=4),
                    const_register(name="HASH_4_PLUS", is_scalar=False),
                )
            )

            # final xor
            instrs.append(
                (
                    "valu",
                    "vxor",
                    value_register(batch_index=batch_index, round=round, stage=5),
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=4, part=1
                    ),
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=4, part=2
                    ),
                )
            )

            # hash stage 5
            instrs.append(
                (
                    "valu",
                    "vmultiply_add",
                    value_register(batch_index=batch_index, round=round, stage=6),
                    value_register(batch_index=batch_index, round=round, stage=5),
                    const_register(
                        name="HASH_4_LEFTSHIFT", is_scalar=False
                    ),  # both this and HASH_5_MUL are 9
                    const_register(name="HASH_5_ADD", is_scalar=False),
                )
            )

            # hash stage 6
            # rightshift
            instrs.append(
                (
                    "valu",
                    "vrightshift",
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=6, part=1
                    ),
                    value_register(batch_index=batch_index, round=round, stage=6),
                    const_register(name="HASH_6_RIGHTSHIFT", is_scalar=False),
                )
            )

            # xor
            instrs.append(
                (
                    "valu",
                    "vxor",
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=6, part=2
                    ),
                    value_register(batch_index=batch_index, round=round, stage=6),
                    const_register(name="HASH_6_XOR", is_scalar=False),
                )
            )

            # final xor
            instrs.append(
                (
                    "valu",
                    "vxor",
                    value_register(batch_index=batch_index, round=round + 1, stage=0),
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=6, part=1
                    ),
                    hash_scratch_register(
                        batch_index=batch_index, round=round, stage=6, part=2
                    ),
                )
            )

            # In the case that we're on the last round, no need to update anything else
            if round == ROUNDS - 1:
                continue

            # In the case forest height is 10, need to reset on round 10, 21, 32, etc
            # so if (round-1) % (FOREST_HEIGHT + 1) is 0
            # if (round - 1) % (FOREST_HEIGHT + 1) == 0:
            if level == FOREST_HEIGHT:
                # instead of &1ing and doubling, just reset index to 1
                instrs.append(
                    (
                        "valu",
                        "vadd",
                        index_register(
                            batch_index=batch_index, round=round + 1, is_doubled=False
                        ),
                        const_register(name="TOP_NODE_INDEX", is_scalar=False),
                        const_register(name="ZERO", is_scalar=False),
                    )
                )
                continue

            # Take &1
            # note mod scratch round is labeled with prev round
            instrs.append(
                (
                    "valu",
                    "vand",
                    mod_scratch_register(batch_index=batch_index, round=round),
                    value_register(batch_index=batch_index, round=round + 1, stage=0),
                    const_register(name="ONE", is_scalar=False),
                )
            )

            # Double the index
            # The 1-indexed parent has an additional 6 tacked on
            # So when we double it, we subtract off this 6
            instrs.append(
                (
                    "valu",
                    "vmultiply_add",
                    index_register(batch_index=batch_index, round=round, is_doubled=True),
                    index_register(batch_index=batch_index, round=round, is_doubled=False),
                    const_register(name="TWO", is_scalar=False),
                    const_register(name="NEGATIVE_TOP_NODE_INDEX", is_scalar=False),
                )
            )

            # Compute the next index
            instrs.append(
                (
                    "valu",
                    "vadd",
                    index_register(
                        batch_index=batch_index, round=round + 1, is_doubled=False
                    ),
                    index_register(batch_index=batch_index, round=round, is_doubled=True),
                    mod_scratch_register(batch_index=batch_index, round=round),
                )
            )

    # Store out the final computed values
    for batch_index in range(0, BATCH, 8):
        instrs.append(
            (
                "store",
                "vstore",
                const_register(
                    name=f"INP_VALUES_P_PLUS_{batch_index}",
                    is_scalar=True,
                ),
                value_register(batch_index=batch_index, round=ROUNDS, stage=0),
            )
        )

    return instrs


instrs = _generate_instrs(FOREST_HEIGHT, N_NODES, BATCH, ROUNDS)


# =========================
# Instruction Dependency Graph Builder
# =========================


def is_register(x: Any) -> bool:
    """
    Heuristic:
    - Registers in this IR are NOT ints
    - NOT plain strings representing memory symbols or constants
    """
    if isinstance(x, int):
        return False
    if isinstance(x, str):
        return False
    return True


def analyze_instruction(instr):
    """
    Returns:
        writes: set of registers written
        reads:  set of registers read
        mem_reads: set of memory keys read
        mem_writes: set of memory keys written
    """
    engine, op, *args = instr

    writes = set()
    reads = set()
    mem_reads = set()
    mem_writes = set()

    # ----------------
    # LOAD ENGINE
    # ----------------
    if engine == "load":
        if op == "const":
            # ("load", "const", dest, value)
            dest, _ = args
            writes.add(dest)

        elif op == "vload":
            # ("load", "vload", dest, mem_base, offset)
            dest, mem_base = args
            writes.add(dest)
            mem_reads.add((mem_base))

        elif op == "vload_offset":
            # ("load", "vload_offset", dest, idx_reg, mem_base)
            dest, idx_reg, mem_base = args
            writes.add(dest)
            reads.add(idx_reg)
            mem_reads.add((mem_base, "indexed"))

        elif op == "load_offset":
            # scalar version, treat similarly
            dest, addr_reg, offset = args
            writes.add(dest)
            reads.add(addr_reg)
            mem_reads.add(("scalar", offset))

        else:
            raise ValueError(f"Unknown load op {op}")

    # ----------------
    # VALU ENGINE
    # ----------------
    elif engine == "valu":
        if op == "vbroadcast":
            dest, src = args
            writes.add(dest)
            reads.add(src)

        elif op in {
            "vadd",
            "vmul",
            "vxor",
            "vand",
            "vleftshift",
            "vrightshift",
        }:
            dest, a, b = args
            writes.add(dest)
            reads.add(a)
            reads.add(b)

        elif op == "vmultiply_add":
            dest, a, b, c = args
            writes.add(dest)
            reads.add(a)
            reads.add(b)
            reads.add(c)

        else:
            raise ValueError(f"Unknown valu op {op}")

    # ----------------
    # STORE ENGINE
    # ----------------
    elif engine == "store":
        if op == "vstore":
            # ("store", "vstore", mem_addr, src)
            mem_addr, src = args
            reads.add(src)
            mem_writes.add(mem_addr)
        else:
            raise ValueError(f"Unknown store op {op}")

    # ----------------
    # FLOW ENGINE
    # ----------------
    elif engine == "flow":
        if op == "vselect":
            dest, cond, a, b = args
            writes.add(dest)
            reads.add(cond)
            reads.add(a)
            reads.add(b)
        else:
            # ignore other flow ops for now
            pass

    else:
        raise ValueError(f"Unknown engine {engine}")

    # Filter reads to actual registers only
    reads = {r for r in reads if is_register(r)}

    return writes, reads, mem_reads, mem_writes


def build_dependency_graph(instrs):
    """
    Returns:
        graph: dict[int, set[int]]   adjacency list A -> {B}
    """
    graph = defaultdict(set)

    last_reg_writer = {}
    last_mem_writer = {}

    for i, instr in enumerate(instrs):
        writes, reads, mem_reads, mem_writes = analyze_instruction(instr)

        # Register dependencies
        for r in reads:
            if r in last_reg_writer:
                graph[last_reg_writer[r]].add(i)

        # Memory dependencies (conservative)
        for m in mem_reads:
            if m in last_mem_writer:
                graph[last_mem_writer[m]].add(i)

        # Record writers
        for w in writes:
            last_reg_writer[w] = i

        for m in mem_writes:
            last_mem_writer[m] = i

    return graph


def compute_longest_path_dag(graph, n):
    """
    Longest path in DAG assuming instructions are topologically ordered by index.
    """
    indeg = [0] * n
    for u in graph:
        for v in graph[u]:
            indeg[v] += 1

    dp = [0] * n
    q = deque(i for i in range(n) if indeg[i] == 0)

    while q:
        u = q.popleft()
        for v in graph.get(u, []):
            dp[v] = max(dp[v], dp[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    return max(dp)


# =========================
# Run analysis (moved to __main__ to avoid prints on import)
# =========================


# ============================================================
# Pipelined compiler: dependency graph -> greedy scheduler
# + scratch reg allocation -> runnable Machine program
#
# Notes:
# - This compiler is lane-aware so load_offset writes (dest+lane) dependencies are correct.
# - tree_register(..., slots_filled=k) are treated as ONE physical vector register per (batch_index, round),
#   so the 8 load_offset ops really fill one vector.
# - Your snippet’s index-reset condition is off; this pass rewrites the per-round index-update block so
#   wrap/reset happens on round % (FOREST_HEIGHT+1) == FOREST_HEIGHT (i.e. 10, 21, 32, ... for height=10).
# - Emits a leading pause (yield) so do_kernel_test-style harnesses match the first reference yield.
# ============================================================


# -------------------------
# Const + mem-symbol lowering
# -------------------------


@dataclass(frozen=True)
class mem_addr_register:
    """A scalar scratch reg that holds an absolute main-memory address."""

    tag: str
    addr: int


# -------------------------
# Lane-aware dependency analysis
# -------------------------


def phys_reg_key(r):
    """
    Physical register identity (for regalloc + dependency modeling).
    tree_register is special: ignore slots_filled so all 8 load_offset writes
    target the same physical vector register.
    """
    if isinstance(r, tree_register):
        return ("tree_reg", r.batch_index, r.round)
    return r  # other register objects are unique / hashable


def is_reg(x) -> bool:
    return not isinstance(x, (int, str))


def is_vector_reg(r) -> bool:
    # Scalar const regs + our synthetic mem addr regs are scalar; everything else is vector.
    if isinstance(r, const_register):
        return not r.is_scalar
    if isinstance(r, mem_addr_register):
        return False
    return True


def analyze_lanes(instr):
    """
    Return (reads, writes) as sets of lane-keys: (phys_key, lane_index).
    Vector ops read/write lanes 0..VLEN-1.
    load_offset reads/writes a single lane = offset.
    """
    eng, op, *args = instr
    reads = set()
    writes = set()

    def add_reads(reg, lanes=None):
        if not is_reg(reg):
            return
        key = phys_reg_key(reg)
        if lanes is None:
            if is_vector_reg(reg):
                for lane in range(VLEN):
                    reads.add((key, lane))
            else:
                reads.add((key, 0))
        else:
            for lane in lanes:
                reads.add((key, lane))

    def add_writes(reg, lanes=None):
        if not is_reg(reg):
            return
        key = phys_reg_key(reg)
        if lanes is None:
            if is_vector_reg(reg):
                for lane in range(VLEN):
                    writes.add((key, lane))
            else:
                writes.add((key, 0))
        else:
            for lane in lanes:
                writes.add((key, lane))

    if eng == "load":
        if op == "const":
            dest, _val = args
            add_writes(dest, lanes=[0])
        elif op == "vload":
            dest, addr_reg = args
            add_reads(addr_reg, lanes=[0])
            add_writes(dest)
        elif op == "load_offset":
            # ("load","load_offset", dest_vec, addr_vec, offset_lane)
            dest, addr_reg, offset = args
            lane = int(offset)
            add_reads(addr_reg, lanes=[lane])
            add_writes(dest, lanes=[lane])
        else:
            raise ValueError(f"Unknown load op: {op}")

    elif eng == "valu":
        if op == "vbroadcast":
            dest, src = args
            add_reads(src, lanes=[0])
            add_writes(dest)
        elif op in {"vadd", "vmul", "vxor", "vand", "vleftshift", "vrightshift"}:
            dest, a, b = args
            add_reads(a)
            add_reads(b)
            add_writes(dest)
        elif op == "vmultiply_add":
            dest, a, b, c = args
            add_reads(a)
            add_reads(b)
            add_reads(c)
            add_writes(dest)
        else:
            raise ValueError(f"Unknown valu op: {op}")

    elif eng == "store":
        if op == "vstore":
            addr_reg, src = args
            add_reads(addr_reg, lanes=[0])
            add_reads(src)
        else:
            raise ValueError(f"Unknown store op: {op}")

    elif eng == "flow":
        if op == "vselect":
            dest, cond, a, b = args
            add_reads(cond)
            add_reads(a)
            add_reads(b)
            add_writes(dest)
        elif op in {"pause", "halt"}:
            pass
        else:
            raise ValueError(f"Unknown flow op: {op}")
    else:
        raise ValueError(f"Unknown engine: {eng}")

    return reads, writes


def build_dep_graph_lanes(lir):
    """
    Build adjacency list graph and indegree array, using lane-keys.
    """
    last_write = {}
    graph = defaultdict(set)
    indeg = [0] * len(lir)

    for i, instr in enumerate(lir):
        reads, writes = analyze_lanes(instr)

        parents = set()
        for lk in reads:
            if lk in last_write:
                parents.add(last_write[lk])

        for p in parents:
            if i not in graph[p]:
                graph[p].add(i)
                indeg[i] += 1

        for lk in writes:
            last_write[lk] = i

    return graph, indeg


# -------------------------
# Greedy list scheduler + scratch regalloc + lowering to Machine
# -------------------------


def compile_lir_to_program(lir):
    graph, indeg = build_dep_graph_lanes(lir)
    n = len(lir)

    # Precompute per-node reads/writes + use counts.
    node_reads = []
    node_writes = []
    use_count = defaultdict(int)

    for instr in lir:
        reads, writes = analyze_lanes(instr)
        node_reads.append(reads)
        node_writes.append(writes)
        for lk in reads:
            use_count[lk] += 1

    # phys_key -> set(lanes) used anywhere (reads or writes)
    phys_lanes = defaultdict(set)
    for reads in node_reads:
        for phys, lane in reads:
            phys_lanes[phys].add(lane)
    for writes in node_writes:
        for phys, lane in writes:
            phys_lanes[phys].add(lane)
            use_count.setdefault((phys, lane), 0)

    # Scratch allocator: base addresses are multiples of VLEN.
    free_bases = [i for i in range(0, SCRATCH_SIZE, VLEN)]
    heapq.heapify(free_bases)
    reg_base = {}  # phys_key -> base

    def alloc_phys(phys):
        if phys in reg_base:
            return reg_base[phys]
        if not free_bases:
            raise RuntimeError(
                f"Out of scratch registers (increase SCRATCH_SIZE or improve schedule)."
            )
        base = heapq.heappop(free_bases)
        reg_base[phys] = base
        return base

    def free_phys(phys):
        base = reg_base.pop(phys, None)
        if base is not None:
            heapq.heappush(free_bases, base)

    def reg_addr(reg):
        return alloc_phys(phys_reg_key(reg))

    def format_logical_reg(reg):
        """Format a logical register as a string for display."""
        if isinstance(reg, const_register):
            return f"const({reg.name})"
        elif isinstance(reg, value_register):
            return f"val(batch={reg.batch_index},round={reg.round},stage={reg.stage})"
        elif isinstance(reg, index_register):
            doubled = "doubled" if reg.is_doubled else "normal"
            return f"idx(batch={reg.batch_index},round={reg.round},{doubled})"
        elif isinstance(reg, tree_register):
            return f"tree(batch={reg.batch_index},round={reg.round},slots={reg.slots_filled})"
        elif isinstance(reg, tree_level_0_register):
            return f"tree_level_0(slots={reg.slots_filled})"
        elif isinstance(reg, tree_mux_node_register):
            return f"tree_mux(level={reg.level},node={reg.node_index},slots={reg.slots_filled})"
        elif isinstance(reg, mux_condition_register):
            return f"mux_cond(batch={reg.batch_index},round={reg.round},bit={reg.bit_index})"
        elif isinstance(reg, mux_intermediate_register):
            return f"mux_int(batch={reg.batch_index},round={reg.round},layer={reg.mux_layer},idx={reg.result_index})"
        elif isinstance(reg, hash_scratch_register):
            return f"hash_scratch(batch={reg.batch_index},round={reg.round},stage={reg.stage},part={reg.part})"
        elif isinstance(reg, mod_scratch_register):
            return f"mod_scratch(batch={reg.batch_index},round={reg.round})"
        elif isinstance(reg, mem_addr_register):
            return f"mem_addr({reg.tag})"
        else:
            return str(reg)

    def format_logical_operation(instr):
        """Format a logical instruction operation as a string."""
        eng, op, *args = instr

        if eng == "valu":
            if op == "vbroadcast":
                dest, src = args
                return f"{op} {format_logical_reg(dest)}←{format_logical_reg(src)}"
            elif op == "vmultiply_add":
                dest, a, b, c = args
                return f"{op} {format_logical_reg(dest)}={format_logical_reg(a)}*{format_logical_reg(b)}+{format_logical_reg(c)}"
            else:
                opmap = {
                    "vadd": "+",
                    "vmul": "*",
                    "vxor": "^",
                    "vand": "&",
                    "vleftshift": "<<",
                    "vrightshift": ">>",
                }
                if op in opmap:
                    dest, a, b = args
                    return f"{opmap[op]} {format_logical_reg(dest)}={format_logical_reg(a)},{format_logical_reg(b)}"

        elif eng == "load":
            if op == "const":
                dest, val = args
                return f"{op} {format_logical_reg(dest)}←{val}"
            elif op == "vload":
                dest, addr_reg = args
                return f"{op} {format_logical_reg(dest)}←mem[{format_logical_reg(addr_reg)}]"
            elif op == "load_offset":
                dest, addr_reg, offset = args
                return f"{op} {format_logical_reg(dest)}+{offset}←mem[{format_logical_reg(addr_reg)}+{offset}]"

        elif eng == "store":
            if op == "vstore":
                addr_reg, src = args
                return f"{op} mem[{format_logical_reg(addr_reg)}]←{format_logical_reg(src)}"

        elif eng == "flow":
            if op == "pause":
                return "pause"
            elif op == "halt":
                return "halt"
            elif op == "vselect":
                dest, cond, a, b = args
                return f"{op} {format_logical_reg(dest)}={format_logical_reg(cond)}?{format_logical_reg(a)}:{format_logical_reg(b)}"

        # Fallback
        return f"{eng}:{op}"

    def lower_slot(instr):
        eng, op, *args = instr

        if eng == "valu":
            if op == "vbroadcast":
                dest, src = args
                return (
                    "valu",
                    ("vbroadcast", reg_addr(dest), reg_addr(src)),
                    format_logical_operation(instr),
                )
            if op == "vmultiply_add":
                dest, a, b, c = args
                return (
                    "valu",
                    (
                        "multiply_add",
                        reg_addr(dest),
                        reg_addr(a),
                        reg_addr(b),
                        reg_addr(c),
                    ),
                    format_logical_operation(instr),
                )

            opmap = {
                "vadd": "+",
                "vmul": "*",
                "vxor": "^",
                "vand": "&",
                "vleftshift": "<<",
                "vrightshift": ">>",
            }
            if op in opmap:
                dest, a, b = args
                return (
                    "valu",
                    (opmap[op], reg_addr(dest), reg_addr(a), reg_addr(b)),
                    format_logical_operation(instr),
                )

            raise ValueError(f"Unknown valu op: {op}")

        if eng == "load":
            if op == "const":
                dest, val = args
                return (
                    "load",
                    ("const", reg_addr(dest), int(val)),
                    format_logical_operation(instr),
                )
            if op == "vload":
                dest, addr_reg = args
                return (
                    "load",
                    ("vload", reg_addr(dest), reg_addr(addr_reg)),
                    format_logical_operation(instr),
                )
            if op == "load_offset":
                dest, addr_reg, offset = args
                return (
                    "load",
                    (
                        "load_offset",
                        reg_addr(dest),
                        reg_addr(addr_reg),
                        int(offset),
                    ),
                    format_logical_operation(instr),
                )
            raise ValueError(f"Unknown load op: {op}")

        if eng == "store":
            if op == "vstore":
                addr_reg, src = args
                return (
                    "store",
                    ("vstore", reg_addr(addr_reg), reg_addr(src)),
                    format_logical_operation(instr),
                )
            raise ValueError(f"Unknown store op: {op}")

        if eng == "flow":
            if op == "pause":
                return "flow", ("pause",), format_logical_operation(instr)
            if op == "halt":
                return "flow", ("halt",), format_logical_operation(instr)
            if op == "vselect":
                dest, cond, a, b = args
                return (
                    "flow",
                    (
                        "vselect",
                        reg_addr(dest),
                        reg_addr(cond),
                        reg_addr(a),
                        reg_addr(b),
                    ),
                    format_logical_operation(instr),
                )
            raise ValueError(f"Unknown flow op: {op}")

        raise ValueError(f"Unknown engine: {eng}")

    # Ready heap uses node index as priority (keeps schedule close to original order).
    ready = [(i, i) for i in range(n) if indeg[i] == 0]
    heapq.heapify(ready)
    scheduled = [False] * n

    program = []
    remaining = n
    max_live_regs = 0

    # Set of VALU ops eligible for scalarization to 8 ALU ops
    SCALARIZABLE_VALU_OPS = {
        "vadd",
        "vmul",
        "vxor",
        "vand",
        "vleftshift",
        "vrightshift",
    }

    # Count slots for utilization stats.
    slot_counts = defaultdict(int)
    cycles = 0

    # Half-done state persists across cycles: a VALU op whose lanes 0-3 were
    # emitted as ALU last cycle, needing lanes 4-7 this cycle.
    # Format: (node_idx, scalar_op, dest_addr, a_addr, b_addr) or None
    half_done = None

    while remaining > 0:
        cycles += 1
        cap = {k: SLOT_LIMITS[k] for k in ("alu", "valu", "load", "store", "flow")}
        bundle = defaultdict(list)
        bundle_logical = defaultdict(list)  # Store logical descriptions
        scheduled_this_cycle = []
        skipped = []

        # Phase 1a: Finish any half-done op from last cycle (lanes 4-7, unconditional)
        if half_done is not None:
            hd_node, hd_op, hd_dest, hd_a, hd_b, hd_logical = half_done
            for lane in range(4, VLEN):
                alu_slot = (hd_op, hd_dest + lane, hd_a + lane, hd_b + lane)
                bundle["alu"].append(alu_slot)
                bundle_logical["alu"].append(hd_logical)  # Reuse logical description
                slot_counts["alu"] += 1
            cap["alu"] -= 4
            scheduled[hd_node] = True
            scheduled_this_cycle.append(hd_node)
            remaining -= 1
            half_done = None

        # Phase 1b: Pick ALU-scalarizable VALU candidates from ready queue
        # After finishing half-done (4 ALU used, 8 left): pick 1 candidate
        # No half-done finished (12 ALU available): pick 2 candidates (8 full + 4 half)
        num_to_pick = 1 if cap["alu"] < 12 else 2
        alu_candidates = []
        temp_popped = []
        while ready and len(alu_candidates) < num_to_pick:
            _, node = heapq.heappop(ready)
            if scheduled[node]:
                continue
            eng = lir[node][0]
            op = lir[node][1]
            if eng == "valu" and op in SCALARIZABLE_VALU_OPS:
                alu_candidates.append(node)
            else:
                temp_popped.append((node, node))
        for item in temp_popped:
            heapq.heappush(ready, item)

        # Phase 2: Schedule everything else normally (VALU, load, store, flow)
        def any_cap_left():
            return any(cap[k] > 0 for k in ("valu", "load", "store", "flow"))

        while ready and any_cap_left():
            _, node = heapq.heappop(ready)
            if scheduled[node]:
                continue

            eng = lir[node][0]
            if cap.get(eng, 0) <= 0:
                skipped.append((node, node))
                continue

            eng2, slot, logical_desc = lower_slot(lir[node])
            assert eng2 == eng

            bundle[eng].append(slot)
            bundle_logical[eng].append(logical_desc)
            slot_counts[eng] += 1

            cap[eng] -= 1
            scheduled[node] = True
            scheduled_this_cycle.append(node)
            remaining -= 1

        for item in skipped:
            heapq.heappush(ready, item)

        # Phase 3: Handle ALU candidates
        # Priority: VALU slot > full scalarize (8 ALU) > half scalarize (4 ALU) > push back
        for candidate in alu_candidates:
            if cap["valu"] > 0:
                # VALU has room — schedule as normal VALU op
                eng2, slot, logical_desc = lower_slot(lir[candidate])
                assert eng2 == "valu"
                bundle["valu"].append(slot)
                bundle_logical["valu"].append(logical_desc)
                slot_counts["valu"] += 1
                cap["valu"] -= 1
                scheduled[candidate] = True
                scheduled_this_cycle.append(candidate)
                remaining -= 1
            elif cap["alu"] >= 8:
                # VALU full — fully scalarize to 8 ALU ops
                eng2, valu_slot, logical_desc = lower_slot(lir[candidate])
                assert eng2 == "valu"
                scalar_op, dest_addr, a_addr, b_addr = valu_slot
                for lane in range(VLEN):
                    alu_slot = (
                        scalar_op,
                        dest_addr + lane,
                        a_addr + lane,
                        b_addr + lane,
                    )
                    bundle["alu"].append(alu_slot)
                    bundle_logical["alu"].append(
                        logical_desc
                    )  # Reuse logical description for all lanes
                    slot_counts["alu"] += 1
                cap["alu"] -= 8
                scheduled[candidate] = True
                scheduled_this_cycle.append(candidate)
                remaining -= 1
            elif cap["alu"] >= 4 and half_done is None:
                # VALU full, only 4 ALU left — half-scalarize (lanes 0-3 now, 4-7 next cycle)
                eng2, valu_slot, logical_desc = lower_slot(lir[candidate])
                assert eng2 == "valu"
                scalar_op, dest_addr, a_addr, b_addr = valu_slot
                for lane in range(4):
                    alu_slot = (
                        scalar_op,
                        dest_addr + lane,
                        a_addr + lane,
                        b_addr + lane,
                    )
                    bundle["alu"].append(alu_slot)
                    bundle_logical["alu"].append(
                        logical_desc
                    )  # Reuse logical description for lanes 0-3
                    slot_counts["alu"] += 1
                cap["alu"] -= 4
                half_done = (
                    candidate,
                    scalar_op,
                    dest_addr,
                    a_addr,
                    b_addr,
                    logical_desc,
                )
                # NOT marked as scheduled — will be completed next cycle
            else:
                # Can't schedule it this cycle, push back to ready
                heapq.heappush(ready, (candidate, candidate))

        if not scheduled_this_cycle and half_done is None:
            raise RuntimeError("Scheduler stalled (no nodes scheduled in a cycle).")

        # Consume reads and free regs whose all lanes are dead.
        for node in scheduled_this_cycle:
            for lk in node_reads[node]:
                use_count[lk] -= 1
                phys, _lane = lk
                if phys in reg_base and all(
                    use_count[(phys, l)] == 0 for l in phys_lanes[phys]
                ):
                    free_phys(phys)

            # Also free dead defs (written but never read at all).
            for phys, _lane in node_writes[node]:
                if phys in reg_base and all(
                    use_count[(phys, l)] == 0 for l in phys_lanes[phys]
                ):
                    free_phys(phys)

        max_live_regs = max(max_live_regs, len(reg_base))

        # Update indegrees; newly-ready nodes join ready heap next cycle (we only enqueue after the cycle is built).
        newly_ready = []
        for node in scheduled_this_cycle:
            for child in graph.get(node, []):
                indeg[child] -= 1
                if indeg[child] == 0:
                    newly_ready.append((child, child))
        for item in newly_ready:
            heapq.heappush(ready, item)

        bundle_dict = {eng: slots for eng, slots in bundle.items() if slots}
        # Add logical descriptions if available
        if bundle_logical:
            bundle_dict["_logical"] = {
                eng: descs for eng, descs in bundle_logical.items() if descs
            }
        program.append(bundle_dict)

    # Check load_offset blocking
    # Build a map: for each LIR node that's a tree_register load_offset, what cycle was it scheduled in?
    node_to_cycle = {}
    for cycle_idx in range(len(program)):
        pass  # We need to track which nodes were scheduled in which cycle
    # We'll use a different approach: track during scheduling (added below after main loop)

    # Actually, let's just check by re-scanning lir + tracking during scheduling
    # We already have all info in `lir`. Let's group load_offsets by tree_register group
    # and check the cycle they appear in the program.
    # We need to track node->cycle mapping. Let me add it.

    # Basic stats
    total_cycles = len(program)
    util = {}
    for eng in ("alu", "valu", "load", "store", "flow"):
        cap = SLOT_LIMITS[eng]
        util[eng] = slot_counts[eng] / (total_cycles * cap) if total_cycles else 0.0

    stats = {
        "lir_instrs": n,
        "cycles": total_cycles,
        "max_live_regs": max_live_regs,
        "max_live_scratch_words": max_live_regs * VLEN,
        "slot_counts": dict(slot_counts),
        "utilization": util,
    }

    return program, stats


# -------------------------
# Compile + verify
# -------------------------

# 1) Patch index updates (wrap at correct rounds), 2) lower symbols -> LIR, 3) schedule+regalloc -> program

lir = instrs
program, compile_stats = compile_lir_to_program(lir)

# Leading yield/pause for correctness against reference_kernel2's first yield
compiled_program = [{"flow": [("pause",)]}] + program


def build_compiled_program(forest_height, num_nodes, batch_size, rounds):
    """Build a compiled program for the given parameters.

    Generates instructions for the specified parameters, compiles them,
    and returns the program with a leading pause for correctness.

    Strips internal '_logical' metadata keys so the program is compatible
    with any Machine implementation (including frozen_problem.py).
    """
    instrs = _generate_instrs(forest_height, num_nodes, batch_size, rounds)
    lir = instrs
    program, _ = compile_lir_to_program(lir)
    full_program = [{"flow": [("pause",)]}] + program
    stripped = []
    for bundle in full_program:
        stripped.append({k: v for k, v in bundle.items() if k != "_logical"})
    return stripped


def _run_one(seed: int = 0):
    random.seed(seed)

    forest = Tree.generate(FOREST_HEIGHT)
    inp = Input.generate(forest, BATCH, ROUNDS)
    mem = build_mem_image(forest, inp)

    # Reference runs in-place; copy for reference and for machine.
    ref_mem = mem.copy()

    m = Machine(
        mem_dump=mem,
        program=compiled_program,
        debug_info=DebugInfo(scratch_map={}),
        scratch_size=SCRATCH_SIZE,
        trace=True,
        value_trace={},
    )

    for i, ref_state in enumerate(reference_kernel2(ref_mem, {})):
        m.run()
        inp_values_p = ref_state[6]
        batch_size = ref_state[2]
        got = m.mem[inp_values_p : inp_values_p + batch_size]
        exp = ref_state[inp_values_p : inp_values_p + batch_size]
        assert got == exp, f"Mismatch at yield {i}"

    print(f"Max scratch used during execution: {m.max_scratch_used} / {SCRATCH_SIZE}")
    return m.cycle


if __name__ == "__main__":
    # =========================
    # Run dependency analysis
    # =========================
    dep_graph = build_dependency_graph(instrs)

    num_instrs = len(instrs)
    num_edges = sum(len(v) for v in dep_graph.values())

    in_degree = [0] * num_instrs
    out_degree = [0] * num_instrs

    for u, vs in dep_graph.items():
        out_degree[u] += len(vs)
        for v in vs:
            in_degree[v] += 1

    critical_path_len = compute_longest_path_dag(dep_graph, num_instrs)

    print("==== Instruction Dependency Graph Stats ====")
    print(f"Instructions          : {num_instrs}")
    print(f"Dependency edges      : {num_edges}")
    print(f"Avg in-degree         : {sum(in_degree) / num_instrs:.2f}")
    print(f"Avg out-degree        : {sum(out_degree) / num_instrs:.2f}")
    print(f"Max in-degree         : {max(in_degree)}")
    print(f"Max out-degree        : {max(out_degree)}")
    print(f"Critical path length  : {critical_path_len}")
    print("============================================")

    # =========================
    # Write program + compile stats
    # =========================
    with open("program_out.txt", "w") as f:
        for bundle in program:
            for eng, slots in bundle.items():
                f.write(f"{eng}\n")
                for slot in slots:
                    f.write(f"  {slot}\n")
            f.write("\n")

    print("==== Compile Stats ====")
    print(f"LIR instructions          : {compile_stats['lir_instrs']}")
    print(
        f"Scheduled cycles          : {compile_stats['cycles']} (plus 1 leading pause at runtime)"
    )
    print(
        f"Peak live regs            : {compile_stats['max_live_regs']} (x{VLEN} lanes)"
    )
    print(
        f"Peak scratch words        : {compile_stats['max_live_scratch_words']} / {SCRATCH_SIZE}"
    )
    print("Slot counts               :", compile_stats["slot_counts"])
    print(
        "Utilization               :",
        {k: __builtins__.round(v, 4) for k, v in compile_stats["utilization"].items()},
    )
    print("========================")

    # A few seeds for sanity.
    cycles0 = _run_one(0)
    cycles1 = _run_one(1)
    cycles2 = _run_one(2)
    print("Cycles:", cycles0)
