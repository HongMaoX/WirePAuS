<div align="center">
<h1> WirePAuS: Auxiliary-free Single-shot Wireframe Parsing
 </h1>
</div>

<div align="center">

![Data License](https://img.shields.io/badge/Data%20License-MIT-blue.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10.0-blue.svg)
</div>

<div align="center">
  📃 <a href="https://ieeexplore.ieee.org/document/10688260">Paper</a> |
  📚 <a href="https://github.com/ennauata/buildings2vec">Data</a> |
  📜 <a href="">License</a>
</div>

## 📝 Introduction

Wireframe parsing aims to identify vectorized line segments as pairs of endpoints from an image. Conventional methods usually require field-specific knowledge for manual introduction of auxiliary processes or auxiliary learning tasks towards satisfactory performances. Such pipelines are, however, characterized by high complexity, insignificant efficiency, and limited space for further performance improvement. 

To address these issues, we propose WirePAuS, a novel Wireframe Parser with an Auxiliary-free Single-shot pipeline, which requires no auxiliary processes or auxiliary learning tasks. This is based on its capability to generate appropriate prior information from a prior-informed feature extractor, which incorporates frequency-domain and Hough-domain prior information on line segments in the backbone. Meanwhile, we devise a structurally compact pipeline that enables the parser to directly predict the focal midpoints as line objects and exploit their displacements for the corresponding endpoints. Our end-to-end trainable WirePAuS is capable to capture rich structural details during single-shot inference. Extensive experiments suggest that the proposed method reaches significantly improved performances for wireframe parsing and outperforms a series of state-of-the-art methods.
<div align="center">
<img src="./assets/pipeline.jpg" style="width: 60%;height: 60%">
</div>

## 🔧 Setup Environment

```shell
conda create -n wirepaus python=3.10
conda activate wirepaus
pip install -r requirements.txt
```

## 📚 Data

You can download the whole evaluation data through the following command from <a href="https://github.com/ennauata/buildings2vec">this repo</a>.

## 📊 Train & Evaluate


Please refer to `experiments/wireframe_parsing.sh` for training and evaluation scripts. You can run the experiments using the provided shell script which contains the necessary commands and configurations for training and evaluating the wireframe parsing model.

## Acknowledgments

This project is built upon and modified from the excellent open-source project [CenterNet](https://github.com/xingyizhou/CenterNet) by Xingyi Zhou. I deeply appreciate the original author for providing such an outstanding work and making the code publicly available.

**Major Modifications:**
* **Dataset Support:** Added support for the "cities" urban wireframe parsing dataset.
* **Core Modules:** Introduced and integrated core wireframe parsing modules, specifically HPII and FGFI.
* **Customization:** Customized training configurations and conducted tailored experiments.

This repository continues to be released under the **MIT License**. Please also refer to the `NOTICE` file in this repository for the license declarations of third-party open-source dependencies used by the original CenterNet.


## 📖 Citation

If you find this repository useful, please consider giving star and citing our paper:

```plaintext

@inproceedings{ji2024wirepaus,
  title={WirePAuS: Auxiliary-free Single-shot Wireframe Parsing},
  author={Ji, Jinkang and Shen, Junao and Wang, Xinyu and Feng, Tian and Wu, Sensen},
  booktitle={2024 IEEE International Conference on Multimedia and Expo (ICME)},
  year={2024},
  url={https://ieeexplore.ieee.org/document/10688260},
}
```