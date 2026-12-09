# VP Model 설명

> 🥈 **최종 2위**, 2021 NIA AI 데이터 구축 해커톤 — 립리딩 음성인식 데이터 과제 부문 (주관: NIA & 마인즈랩, 2021.12)

## 모델 구조
 
<img width="3200" height="1300" alt="architecture" src="https://github.com/user-attachments/assets/279292fc-752a-431f-8bd8-4272b90e9b67" />

- **Visual stream:** 입술 영상 프레임 → 3D Conv → MS-TCN → ShuffleNet
- **Audio stream:** 음성 → FSN(FullSubNet, 노이즈 제거) → Transformer Encoder
- 두 스트림을 Bi-LSTM으로 결합하고, CTC loss와 Transformer Decoder의 Attention loss로 자모 단위 학습

## 환경 설정
 
Python 3.8.12, PyTorch 1.9.0 (CUDA 11.1) 기준
 
```bash
conda create -n vp python=3.8.12 -y
conda activate vp
 
# PyTorch (CUDA 11.1 빌드)
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 torchaudio==0.9.0 \
    -f https://download.pytorch.org/whl/torch_stable.html
 
# 라이브러리 설치
pip install -r requirements.txt
 
# ffmpeg 프로그램 (영상 프레임 변환에 필요)
conda install -c conda-forge ffmpeg -y   # 또는 sudo apt install ffmpeg
```
 
> `requirements.txt`의 `ffmpeg`는 파이썬 래퍼 패키지이므로, ffmpeg 프로그램은 별도 설치 필요
 
## 작업 폴더 구성 및 설명
 
```
Final_Test
├── data                          # (pre-processed) data
│   ├── grapheme_labels           # 레이블을 자소로 변환한 파일 폴더
│   ├── id_labels                 # 자소 레이블을 id 레이블로 변환한 파일 폴더
│   ├── Noise                     # Noise 폴더
│   ├── Noisy                     # Train 음성 파일에 Noise를 섞은 파일 폴더
│   ├── Noisy_wav                 # Noise 제거 모델로 추론하여 노이즈를 제거한 음성 파일 폴더
│   ├── raw_data_zip              # Train.zip, Test.zip, Noise.zip 등을 모아둔 폴더
│   ├── Test                      # 대회에서 제공한 Test 파일 폴더
│   │   ├── Audio                 # 원본 Audio 파일
│   │   ├── Video                 # 원본 Video 파일
│   │   ├── Denoise_wav           # 노이즈 처리 모델로 전처리한 Audio 파일
│   │   ├── Video_fps             # 비디오 프레임 전처리한 폴더
│   │   └── Video_npy             # 비디오를 넘파이로 변환한 폴더
│   ├── Train                     # 대회에서 제공한 Train 파일 폴더
│   ├── Video_npy                 # 25프레임 비디오를 넘파이로 변환한 파일 폴더
│   ├── Video25                   # 30프레임 원본 mp4 파일을 25프레임으로 변환한 파일 폴더
│   └── 기타
├── model                         # model directory
│   ├── pretrained_weights        # 노이즈 제거 모델 사전학습 가중치
│   │   └── fullsubnet_best_model_58epochs.tar   # 공개 사전학습 가중치 (FullSubNet)
│   ├── FusionNet.py              # 비디오넷과 오디오넷을 결합하는 모델 아키텍처
│   ├── Videonet.py               # 비디오 파일 처리 모델
│   └── vpmodel.py                # 음성 파일 처리 및 최종 통합 모델 아키텍처
├── checkpoint                    # model save / load 관련 (epoch별 저장한 모델)
├── dataloader.py                 # 데이터셋 및 데이터 로더 구현
├── fsn.py                        # 노이즈와 합성한 wav 파일 노이즈 제거 (노이즈 제거 모델)
├── Label2id.py                   # 자소 변환 및 txt2id 변환
├── mp4tonpy.py                   # 25프레임 비디오를 넘파이로 변환
├── Noise.py                      # 노이즈와 wav 파일 합성
├── fps_changer.py                # 30프레임 원본 mp4를 25프레임으로 변환
├── main.py                       # 최종 실행
├── requirements.txt              # 필요 라이브러리
└── README.md                     # 설명
```
 
## 진행 절차 설명
 
> 모든 경로는 레포지토리 루트(`Final_Test/`) 기준 상대 경로이며, 각 스크립트 안의 경로 변수를 환경에 맞게 수정하여 사용
 
### 1. Train 음성 데이터 전처리
 
**1-1. 음성 데이터에 노이즈 합성 (`Noise.py`)**
 
```python
song_list   = './data/Train/Train/Audio'  # 원본 Audio 경로
noise_list  = './data/Noise/'             # 원본 Noise 경로
output_path = './data/Noisy'              # Audio + Noise 합성 파일 저장 경로
```
 
**1-2. 시드 고정 후 노이즈 제거 모델로 wav 추출 (`fsn.py`)**
 
> ⚠️ 학습 시에는 `fsn.py`의 주석을 **반드시 해제** (주석은 추론 시에만 필요)
 
```python
checkpoint_path  = './model/pretrained_weights/fullsubnet_best_model_58epochs.tar'  # FullSubNet Pretrained Weights 경로
output_dir       = './data/Noisy_wav'  # 노이즈 제거된 wav 저장 경로
dataset_dir_list = ['./data/Noisy']    # 1-1에서 생성한 Noisy 파일 경로
```
 
### 2. Train 영상 데이터 전처리
 
**2-1. 30프레임 mp4를 25프레임으로 변환 (`fps_changer.py`)**
 
```python
fps_changer = FpsChanger(
    data_folder='./data/Train/Train/Video',    # 원본 Video 경로
    fps_folder='./data/Train/Train/Video25',   # 25프레임 변환 파일 저장 경로
    target_fps=25,
)
```
 
**2-2. 25프레임 비디오를 넘파이로 변환 (`mp4tonpy.py`)**
 
> ⚠️ 실행 전 `Video_npy` 폴더 생성 필요 (경로는 폴더 구성 참조)
 
### 3. 레이블 변환
 
`Label2id.py`로 레이블을 자모 형태로 변환
 
> ⚠️ 실행 전 `data` 폴더 안에 `grapheme_labels`, `id_labels` 폴더 생성 필요
 
```python
jamo('./data', label)  # data 안에 label 폴더가 있으면 data 폴더 경로 입력
 
# Noisy_wav / Video_npy / grapheme_labels(자모 처리 완료) 폴더 경로
audio_paths = sorted(glob.glob('./data/Noisy_wav/*_sr.wav'), key=lambda x: x.split('_')[-2])
video_paths = sorted(glob.glob('./data/Video_npy/*.npy'), key=lambda x: x.split('_')[-1])
label_paths = sorted(glob.glob('./data/grapheme_labels/*.txt'), key=lambda x: x.split('_')[-1])
```
 
### 4. 학습
 
**단일 GPU**
 
```bash
python main.py
```
 
- 비디오넷과 오디오넷의 출력을 퓨전넷으로 결합
- 결합된 표현을 Decoder에 입력하여 최종 예측
 
**멀티 GPU (권장)**
 
```bash
accelerate launch main_mg.py
```
 
### 5. 추론
 
`Inference.py`로 추론 실행 (Test 폴더 하위 경로는 자동 생성)
 
```python
video_path          = './data/Test/Video'       # 비디오 원본 폴더
video25_path        = './data/Test/Video_fps'   # 프레임 전처리 후 폴더
video_npy_path      = './data/Test/Video_npy'   # 비디오 넘파이 파일 폴더
audio_path          = './data/Test/Audio'       # 오디오 원본 폴더
fsn_checkpoint_path = './model/pretrained_weights/fullsubnet_best_model_58epochs.tar'  # FSN Pretrained Weights 경로
output_dir          = './data/Test/Denoise_wav' # FSN 통과 후 저장 경로
```
 
```bash
python Inference.py
```
 
## Pretrained Weights
 
노이즈 제거 모델은 공개된 [FullSubNet](https://github.com/haoxiangsnr/FullSubNet) 사전학습 가중치(`fullsubnet_best_model_58epochs.tar`) 사용
