

# 4D-Animal: Reconstrucción libre de animales 3D animables a partir de videos

| [**ArXiv**](https://arxiv.org/pdf/2507.10437) | [**Code**](https://github.com/zhongshsh/4D-Animal) |

Este repositorio contiene la implementación oficial del artículo:  
**4D-Animal: Reconstrucción libre de animales 3D animables a partir de videos**

**Autores:**  
[Shanshan Zhong](https://github.com/zhongshsh/4D-Animal), [Jiawei Peng](https://scholar.google.com/citations?user=4jdUy5AAAAAJ), [Zehan Zheng](https://scholar.google.com/citations?user=Pig6X6MAAAAJ), [Zhongzhan Huang](https://scholar.google.com/citations?user=R-b68CEAAAAJ), [Wufei Ma](https://scholar.google.com/citations?user=mYkvHdIAAAAJ), [Guofeng Zhang](https://scholar.google.com/citations?user=vl0mzhEAAAAJ), [Qihao Liu](https://scholar.google.com/citations?user=WFl3hH0AAAAJ), [Alan Yuille](https://scholar.google.com/citations?user=FJ-huxgAAAAJ), [Jieneng Chen](https://scholar.google.com/citations?user=yLYj88sAAAAJ)


## Novedades
- **2025-11-11**: Nuestro artículo ha sido aceptado en WACV 2026 🎉🎉
- **2025-07-15**: Lanzamiento inicial del código 🎉


## Preparación

Clona el repositorio:
```sh
git clone https://github.com/zhongshsh/4D-Animal
cd 4D-Animal
```

Crea y activa el entorno de conda:
```sh
conda create -n animal python=3.10 -y
conda activate animal
```

Instala las dependencias requeridas:
```sh
pip uninstall torch torchvision torchaudio
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

pip install git+https://github.com/facebookresearch/detectron2@main#subdirectory=projects/DensePose

pip install cogapp triton plotly
git clone https://github.com/facebookresearch/lightplane
cd lightplane
pip install -e .

pip install --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt241/download.html

pip install pandas sqlalchemy plotly hydra-core tensorboard lpips opencv-python imageio[ffmpeg] pyyaml Pillow natsort
```

Descarga [external_data.tar.gz](https://huggingface.co/datasets/zhongshsh/4D-Animal/blob/main/external_data.tar.gz) y descomprime el archivo.

```sh
wget --header "Authorization: Bearer your_hf_token" https://huggingface.co/datasets/zhongshsh/4D-Animal/resolve/main/external_data.tar.gz 
tar -xzvf external_data.tar.gz
```
💡 Reemplaza your_hf_token con tu token de HuggingFace desde https://huggingface.co/settings/tokens.

## Optimizar una escena CoP3D

Para optimizar una escena CoP3D (por ejemplo, `1030_23106_17099`) y guardar los resultados en el directorio `experiments`:

```sh
python main_optimize_scene.py 'exp.sequence_index="1030_23106_17099"' 'exp.experiment_folder="experiments"'
```

Los hiperparámetros para la reconstrucción pueden modificarse en `config/config.yaml`.

## Visualizar la Reconstrucción

Para visualizar la reconstrucción de un modelo entrenado:

```sh
python main_visualize_reconstruction.py --archive_path experiments/1030_23106_17099
```

## Agradecimientos

Expresamos nuestro sincero agradecimiento a los autores de [Animal Avatar](https://arxiv.org/pdf/2403.17103) por su repositorio de código bien estructurado e inspirador, el cual sirvió como una referencia valiosa para nuestra implementación.

También agradecemos a los desarrolladores de los siguientes proyectos [DINO](https://github.com/facebookresearch/dino), [CSE](https://arxiv.org/pdf/2011.12438), [PartGLEE](https://github.com/ProvenceStar/PartGLEE), y [BootsTAP](https://bootstap.github.io/) por contribuir con modelos tan impresionantes a nuestra comunidad. 

## Citación

Si consideras que nuestro trabajo es útil, por favor considera citarlo:
```
@article{zhong20254danimal,
  title={4D-Animal: Freely Reconstructing Animatable 3D Animals from Videos},
  author={Zhong, Shanshan and Peng, Jiawei and Zheng, Zehan and Huang, Zhongzhan and Ma, Wufei and Zhang, Guofeng and Liu, Qihao and Yuille, Alan and Chen, Jieneng},
  journal={ArXiv},
  year={2025},
  volume={abs/2507.10437},
}
```
