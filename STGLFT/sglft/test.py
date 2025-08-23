# flake8: noqa
import os.path as osp
import torch
import SGLFT.archs
import SGLFT.data
import SGLFT.models
import SGLFT.losses
import SGLFT.archs.ops_dcnv3
from basicsr.test import test_pipeline






if __name__ == '__main__':
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    test_pipeline(root_path)
