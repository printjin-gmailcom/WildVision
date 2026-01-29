import os
import time
import random
import shutil
import glob
import urllib.request
import pandas as pd

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from PIL import Image

classes = ["lion", "tiger", "leopard", "cheetah"]
base_dir = "./dataset"
original_dir = os.path.join(base_dir, "original")
train_dir = os.path.join(base_dir, "train")
test_dir = os.path.join(base_dir, "test")

for d in [original_dir, train_dir, test_dir]:
    os.makedirs(d, exist_ok=True)
    for c in classes:
        os.makedirs(os.path.join(d, c), exist_ok=True)

def selenium_scroll(driver):
    last_height = driver.execute_script("return document.body.scrollHeight")
    while True:
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)
        new_height = driver.execute_script("return document.body.scrollHeight")
        if new_height == last_height:
            break
        last_height = new_height

def crawl_images(keyword, save_path, max_images=300):
    options = webdriver.ChromeOptions()
    options.add_argument("lang=ko_KR")
    options.add_argument("window-size=1920x1080")

    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    driver.get("https://www.google.com/imghp")

    search = driver.find_element(By.NAME, "q")
    search.send_keys(keyword)
    search.send_keys(Keys.RETURN)

    time.sleep(2)
    selenium_scroll(driver)

    images = driver.find_elements(By.CSS_SELECTOR, "img.rg_i")
    urls = []

    for img in images:
        src = img.get_attribute("src")
        if src:
            urls.append(src)

    driver.quit()

    urls = pd.Series(urls).unique()

    for i, url in enumerate(urls[:max_images]):
        try:
            urllib.request.urlretrieve(url, os.path.join(save_path, f"{keyword}_{i}.jpg"))
        except:
            pass

for c in classes:
    crawl_images(c, os.path.join(original_dir, c), max_images=300)

def rename_images(folder, prefix):
    files = sorted(glob.glob(os.path.join(folder, "*")))
    for i, f in enumerate(files):
        os.rename(f, os.path.join(folder, f"{prefix}_{i:03d}.jpg"))

for c in classes:
    rename_images(os.path.join(original_dir, c), c)

def split_data(class_name, ratio=0.2):
    src = sorted(glob.glob(os.path.join(original_dir, class_name, "*")))
    test_count = round(len(src) * ratio)
    test_files = random.sample(src, test_count)
    train_files = [x for x in src if x not in test_files]

    for f in train_files:
        shutil.copy(f, os.path.join(train_dir, class_name))
    for f in test_files:
        shutil.copy(f, os.path.join(test_dir, class_name))

for c in classes:
    split_data(c, ratio=0.2)

for c in classes:
    rename_images(os.path.join(train_dir, c), c)
    rename_images(os.path.join(test_dir, c), c)

transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

trainset = torchvision.datasets.ImageFolder(root=train_dir, transform=transform_train)
testset = torchvision.datasets.ImageFolder(root=test_dir, transform=transform_test)

train_loader = DataLoader(trainset, batch_size=16, shuffle=True, num_workers=2)
test_loader = DataLoader(testset, batch_size=16, shuffle=False, num_workers=2)

print("Train size:", len(trainset))
print("Test size:", len(testset))
print("Classes:", trainset.classes)
