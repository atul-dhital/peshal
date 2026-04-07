## 1) Train In Google Colab (Using Current Dataset)

Upload this dataset folder to Colab (or mount Google Drive), then run:

```bash
pip install -q -r requirements-colab.txt
python train_export_tflite_colab.py \
  --dataset_root /content/roboflow \
  --output_dir /content/roboflow/colab_artifacts \
  --image_size 160 \
  --batch_size 32 \
  --head_epochs 10 \
  --finetune_epochs 8
```

Outputs created:

- `/content/roboflow/colab_artifacts/student_behavior_fp32.tflite`
- `/content/roboflow/colab_artifacts/student_behavior_int8.tflite`
- `/content/roboflow/colab_artifacts/labels.txt`
- `/content/roboflow/colab_artifacts/model_metadata.json`
- `/content/roboflow/colab_artifacts/saved_model/`


## 2) Copy Model To Coral Dev Board (Mendel)

From your PC/Colab VM, copy files to Mendel:

```bash
scp /content/roboflow/colab_artifacts/student_behavior_int8.tflite mendel@192.168.101.2:~/student_attention/models/
scp /content/roboflow/colab_artifacts/labels.txt mendel@192.168.101.2:~/student_attention/models/
```

If your board is on another subnet, replace the IP with your actual board IP (for example `192.168.18.x`).


## 3) SSH And Prepare Runtime On Mendel

```bash
ssh mendel@192.168.101.2
mkdir -p ~/student_attention/models ~/student_attention/videos ~/student_attention/frames
cd ~/student_attention/models
wget https://github.com/google-coral/test_data/raw/master/ssd_mobilenet_v2_face_quant_postprocess_edgetpu.tflite -O face_detector_edgetpu.tflite
sudo apt update
sudo apt install -y python3-opencv opencv-data
```

Optional pip-based runtime dependencies:

```bash
pip3 install -r requirements-mendel.txt
```


## 4) Run Attention System With Your Dataset Model

Copy `attention_system_dataset_tflite.py` to `~/student_attention/`, then run:

```bash
cd ~/student_attention
python3 attention_system_dataset_tflite.py \
  --video videos/classroom_test.mp4 \
  --face_model models/face_detector_edgetpu.tflite \
  --behavior_model models/student_behavior_int8.tflite \
  --labels models/labels.txt \
  --face_threshold 0.05
```


## 5) Optional Edge TPU Compile For Behavior Model

If you want to run the behavior model on Edge TPU too, compile it on a machine with `edgetpu_compiler`:

```bash
edgetpu_compiler student_behavior_int8.tflite
```

Then deploy the compiled output (usually `student_behavior_int8_edgetpu.tflite`) and point `--behavior_model` to that file.
