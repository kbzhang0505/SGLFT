# flake8: noqa
import os.path as osp
import sys
sys.path.append('F:/1/SGLFT-main/SGLFT')
sys.path.append('F:/1/SGLFT-main/SGLFT/archs')
sys.path.append('F:/1/SGLFT-main/SGLFT/data')
sys.path.append('F:/1/SGLFT-main/SGLFT/models')



import SGLFT.archs
import SGLFT.data
import SGLFT.models
import SGLFT.losses
import SGLFT.archs.ops_dcnv3
from basicsr.train import train_pipeline

if __name__ == '__main__':
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    train_pipeline(root_path)
