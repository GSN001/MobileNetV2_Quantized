"""MobileNetV2 adapted for 32 x 32 CIFAR-10 images."""

import torchvision

def mobilenet(do=0.3):
  # Reduce early downsampling and use a ten-class classifier.
  model = torchvision.models.mobilenet_v2(weights=None, num_classes=10, dropout=do)
  model.features[0][0].stride = (1, 1)
  model.features[2].conv[1][0].stride = (1, 1)
  return model
