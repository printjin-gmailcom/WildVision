# 🐾 WildVision

## ❓ WildVision이 뭐예요?

* **WildVision**은 웹에서 직접 수집한 야생동물 이미지를 기반으로 **이미지 분류 모델을 학습하고 fine-tuning까지 수행하는 컴퓨터 비전 프로젝트**입니다.
* Selenium 기반 이미지 크롤링부터 데이터 정제, 전처리, ResNet50 transfer learning 및 two-stage fine-tuning까지 **엔드투엔드 학습 파이프라인을 구현하는 것**을 목표로 합니다.
* PyTorch 최신 API와 실무 스타일 학습 구조를 적용하여 실제 이미지 분류 프로젝트 전체 흐름을 경험할 수 있도록 설계했습니다.



## 🌐 실행 환경

* 로컬 실행 기반 프로젝트  
* 웹 서비스는 제공하지 않으며, 학습 및 테스트는 로컬 Python 환경에서 수행합니다  



## 🙋‍♂️ 어떻게 사용하나요?

1. 분류할 클래스 키워드를 설정합니다. (예: lion, tiger, leopard, cheetah)  
2. Selenium을 이용해 Google Image Search에서 이미지를 자동 수집합니다.  
3. 데이터를 train / test로 분리하고 전처리를 수행합니다.  
4. ResNet50 pretrained 모델을 불러와 transfer learning을 진행합니다.  
5. Two-stage fine-tuning 후 테스트 데이터로 최종 성능을 평가합니다.  



## 🛠 주요 기능

### 1. 이미지 크롤링 및 데이터 구축
   * Selenium + ChromeDriver 기반 Google Image 크롤링  
   * 클래스별 자동 폴더 생성 및 파일 rename  
   * Train / Test 데이터 자동 분리  

### 2. 데이터 전처리
   * Resize, Random Flip, Rotation 등 augmentation 적용  
   * ImageNet mean / std 기반 정규화  
   * torchvision `ImageFolder` + `DataLoader` 사용  

### 3. Transfer Learning & Fine-tuning
   * ResNet50 pretrained 모델 사용 (torchvision 최신 weights API)  
   * Two-stage 학습 구조  
     * Stage 1: Backbone freeze + FC layer 학습  
     * Stage 2: 전체 파라미터 fine-tuning  
   * Early Stopping + ReduceLROnPlateau scheduler 적용  
   * GPU 사용 시 AMP(Mixed Precision) 자동 활성화  

### 4. 모델 저장 및 평가
   * Validation loss 기준 best model 자동 저장  
   * 최종 모델 로드 후 test accuracy 출력  



## 💻 설치 및 실행 방법

### 설치 절차

1. 레포지토리 클론

```bash
git clone https://github.com/your-username/WildVision.git
cd WildVision
```

2. 가상환경 생성 및 활성화

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

3. 의존성 설치

```bash
pip install -r requirements.txt
```


## ▶️ 실행 순서

1. 데이터 수집 및 전처리

```bash
python data_prepare.py
```


2. 학습 및 fine-tuning

```bash
python train_and_finetune_upgrade.py
```



## 🛠 기술 스택

* **언어**: Python
* **딥러닝 프레임워크**: PyTorch, torchvision
* **모델**: ResNet50 (ImageNet pretrained)
* **크롤링**: Selenium, ChromeDriver, urllib
* **데이터 처리**: PIL, NumPy
* **학습 기법**:

  * Transfer Learning
  * Two-stage Fine-tuning
  * Early Stopping
  * ReduceLROnPlateau Scheduler
  * Mixed Precision (AMP)



## 📚 참고 및 출처

* PyTorch Official Documentation
* torchvision Models Documentation
* Selenium WebDriver Documentation
* ImageNet Pretrained Models




## 🔄 버전 및 업데이트 정보

* **현재 버전**: 1.0.0
* **최신 업데이트**: 2025년 3월

**향후 업데이트 예정**
  * Validation set 분리 옵션 추가
  * EfficientNet / ViT 모델 실험 버전 추가
  * Confusion Matrix 및 성능 시각화
  * 데이터 중복 제거 및 품질 필터링 기능



## ❓ FAQ

* **Q1. 크롤링한 이미지는 자동으로 학습에 바로 쓰이나요?**
A. 기본적인 필터링과 전처리는 수행되지만, 일부 잘못된 이미지가 포함될 수 있어 수동 검토를 권장합니다.

* **Q2. GPU가 없어도 실행 가능한가요?**
A. 네. CPU 환경에서도 실행 가능하며, GPU 사용 시 자동으로 mixed precision이 활성화됩니다.

* **Q3. 다른 클래스나 데이터셋으로도 사용 가능한가요?**
A. 가능합니다. `classes` 변수와 데이터 폴더 구조만 수정하면 동일한 파이프라인으로 학습할 수 있습니다.