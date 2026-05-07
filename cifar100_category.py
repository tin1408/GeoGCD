import numpy as np
import torch
from torch.autograd import Variable

# CIFAR-100: 100 fine classes → 20 coarse superclasses
# trees[i] = [fine_id (1-indexed), coarse_id (1-indexed)]
# Compatible with cars_category.py (2-level) pattern.
#
# Coarse class names (0-indexed):
#  0: aquatic_mammals   1: fish              2: flowers
#  3: food_containers   4: fruit_and_veg     5: household_elec
#  6: household_furn    7: insects           8: large_carnivores
#  9: large_man_made   10: large_natural    11: large_omni_herb
# 12: medium_mammals   13: non_insect_inv   14: people
# 15: reptiles         16: small_mammals    17: trees
# 18: vehicles_1       19: vehicles_2

_fine_to_coarse = [
    4, 1, 14,  8,  0,  6,  7,  7, 18,  3,   # 0-9   apple..bottle
    3, 14,  9, 18,  7, 11,  3,  9,  7, 11,   # 10-19 bowl..cattle
    6, 11,  5, 10,  7,  6, 13, 15,  3, 15,   # 20-29 chair..dinosaur
    0, 11,  1, 10, 12, 14, 16,  9, 11,  5,   # 30-39 dolphin..keyboard
    5, 19,  8,  8, 15, 13, 14, 17, 18, 10,   # 40-49 lamp..mountain
   16,  4, 17,  4,  2,  0, 17,  4, 18, 17,   # 50-59 mouse..pine_tree
   10,  3,  2, 12, 12, 16, 12,  1,  9, 19,   # 60-69 plain..rocket
    2, 10,  0,  1, 16, 12,  9, 13, 15, 13,   # 70-79 rose..spider
   16, 19,  2,  4,  6, 19,  5,  5,  8, 19,   # 80-89 squirrel..tractor
   18,  1,  2, 15,  6,  0, 17,  8, 14, 13,   # 90-99 train..worm
]

# trees: 1-indexed [fine_id, coarse_id]  — matches cars_category.py convention
trees = [[i + 1, c + 1] for i, c in enumerate(_fine_to_coarse)]

# Alias used by data/cifar.py
coarse_labels = trees


def get_order_family_target(targets):
    """Return 0-indexed coarse labels as a CUDA tensor."""
    coarse = [trees[targets[i]][1] - 1 for i in range(len(targets))]
    return Variable(torch.from_numpy(np.array(coarse)).cuda())


def get_order_family_target_np(targets):
    """Return 1-indexed coarse labels as a plain list (for np/eval use)."""
    return [trees[targets[i]][1] for i in range(len(targets))]
