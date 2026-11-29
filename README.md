# Exploring the Connection Between Uncertainty and Tissue Boundaries in Medical Image Segmentation
The official implementation of "Exploring the Connection Between Uncertainty and Tissue Boundaries in Medical Image Segmentation".

Authors: Na Zeng, Qiao Lin, Xingyue Wang, Jiang Liu, Jonathan M. Garibaldi

More detailed information please see our [PAPER](https://ieeexplore.ieee.org/document/11643312) or [PROJECT PAGE](https://nazeng1224.github.io/EUGB_Loss/).

## Abstract
Automatic medical image segmentation, as a prerequisite for clinical quantitative analysis, forms the basis of computer-aided diagnosis. However, blurry object boundaries caused by factors such as imaging quality and inherent physiological properties of tissues or lesions are the main causes of imprecise segmentation. This aligns with the common understanding that high uncertainty and misclassification tend to occur at boundaries in segmentation. To address the challenge, we investigate this phenomenon and explore the connection between uncertainty and tissue boundaries by analysing various tissues. Then an Evidential Uncertainty-Guided Boundary (EUGB) loss is further proposed to demonstrate that uncertainty information can indeed facilitate combating boundary segmentation errors. The proposed EUGB loss not only emphasizes challenging pixels along blurry boundaries using evidential uncertainty, but also introduces a regularization term that constrains uncertainty learning by penalizing incorrect predictions and reinforcing correct ones. The effectiveness of the proposed EUGB loss is verified in the public LIDC-IDRI, ISIC 2018, and OCTA-500 datasets with two classic medical image segmentation networks (U-Net and TransU-Net). Experimental results demonstrate that the proposed loss outperforms seven other segmentation loss functions in terms of boundary segmentation, while maintaining competitive region-level segmentation accuracy. Beyond introducing a new loss function, this paper provides empirical insights for selecting appropriate loss functions across different application scenarios. We systematically analyze the strengths and limitations of existing losses from multiple perspectives, including reliability and dataset characteristics. This analysis offers practical insights that enable researchers and practitioners to optimize segmentation performance based on specific data attributes.

## Dataset
* LIDC-IDRI
  Webpage: https://www.cancerimagingarchive.net/collection/lidc-idri/

* ISIC 2018
  Webpage: https://challenge.isic-archive.com/data/#2018
  
* OCTA-500
  Webpage: https://ieee-dataport.org/open-access/octa-500

## Code
The implementation of the proposed EUGB loss please see EUGBLoss.py.

## Citation
```bash
@article{zeng2026exploring,
  title={Exploring the Connection between Uncertainty and Tissue Boundaries in Medical Image Segmentation},
  author={Zeng, Na and Lin, Qiao and Wang, Xingyue and Liu, Jiang and Garibaldi, Jonathan M},
  journal={IEEE Transactions on Medical Imaging},
  year={2026},
  publisher={IEEE}
}
```
