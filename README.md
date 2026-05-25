# Coin-Detection-using-OpenCV-in-Python

## Name : SANTHOSH KUMAR A
## Reg.No: 212224230250

# Aim:
To develop an AI-based image processing system that can automatically detect and count coins in an image using Python and OpenCV, while visualizing all the intermediate processing steps such as grayscale conversion, blurring, edge detection, and contour detection.

# OBJECTIVE:

1. To apply fundamental computer vision techniques to identify circular objects (coins).

2. To understand the use of image preprocessing and feature extraction using OpenCV.

3. To display all intermediate outputs to explain how detection is achieved.

4. To count and label the number of coins accurately.

# ALGORITHM:
1. Start

2. Input the image (coins image file).

3. Convert the image to grayscale to simplify analysis.

4. Apply Gaussian Blur to reduce image noise and smooth edges.

5. Apply Canny Edge Detection to find edges of coins.

6. Find Contours in the edge-detected image.

7. Filter Contours based on area (to remove small noise).

8.Draw circles around detected coins and assign serial numbers.

9.Count the total number of coins detected.

10. End.

# Program:
```PYTHON

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
image_path = "coin.jpg" 
# Load image
image = cv2.imread("C:\\Users\\admin\\Downloads\\CoinsA.png")

imageRGB = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
print("SANTHOSH KUMAR A")
print("212224230250")

plt.imshow(imageRGB)
plt.title("Original Image")
plt.axis("off")
plt.show()
# Gray Image
imageGray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plt.imshow(imageGray, cmap='gray')
print("SANTHOSH KUMAR A")
print("212224230250")
plt.title("Gray Image")
plt.axis("off")
plt.show()
# Image Channels

imageB, imageG, imageR = cv2.split(image)
plt.figure(figsize=(15,5))
print("SANTHOSH KUMAR A")
print("212224230250")
plt.subplot(131)
plt.imshow(imageB, cmap='gray')
plt.title("Blue Channel")

plt.subplot(132)
plt.imshow(imageG, cmap='gray')
plt.title("Green Channel")

plt.subplot(133)
plt.imshow(imageR, cmap='gray')
plt.title("Red Channel")

plt.show()

# Threshold Image
ret, imageThresh = cv2.threshold(
    imageGray,
    120,
    255,
    cv2.THRESH_BINARY_INV
)
print("SANTHOSH KUMAR A")
print("212224230250")
plt.imshow(imageThresh, cmap='gray')
plt.title("Threshold Image")
plt.axis("off")
plt.show()
  

# Step 2: Convert Image to Grayscale

kernel = np.ones((5,5), np.uint8)

imageDilated1 = cv2.dilate(
    imageThresh,
    kernel,
    iterations=1
)
print("SANTHOSH KUMAR A")
print("212224230250")

plt.imshow(imageDilated1, cmap='gray')
plt.title("Dilated Image 1")
plt.axis("off")
plt.show()

# Image Dilatation

imageDilated2 = cv2.dilate(
    imageDilated1,
    kernel,
    iterations=1
)
print("SANTHOSH KUMAR A")
print("212224230250")

plt.imshow(imageDilated2, cmap='gray')
plt.title("Dilated Image 2")
plt.axis("off")
plt.show()

# Kernel Erode

kernelErode = np.ones((3,3), np.uint8)

imageEroded = cv2.erode(
    imageDilated2,
    kernelErode,
    iterations=1
)
print("SANTHOSH KUMAR A")
print("212224230250")
plt.imshow(imageEroded, cmap='gray')
plt.title("Eroded Image")
plt.axis("off")
plt.show()

# Params
params = cv2.SimpleBlobDetector_Params()

params.filterByArea = True
params.minArea = 100

params.filterByCircularity = False
params.filterByConvexity = False
params.filterByInertia = False

detector = cv2.SimpleBlobDetector_create(params)

keypoints = detector.detect(imageEroded)

print("Coins Detected:", len(keypoints))

## Output:
Coins Detected: 9


# Step 3: Split Image into R,G,B Channels

detectedCoins = cv2.drawKeypoints(
    imageRGB,
    keypoints,
    np.array([]),
    (255, 0, 0),
    cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)
print("SANTHOSH KUMAR A")
print("212224230250")

plt.figure(figsize=(10,10))
plt.imshow(detectedCoins)
plt.title(f"Coins Detected: {len(keypoints)}")
plt.axis("off")
plt.show()

```

# Output:

<img width="950" height="500" alt="download" src="https://github.com/user-attachments/assets/8c9bd273-12cc-41b8-b495-62d68f760adf" />
<img width="960" height="225" alt="image" src="https://github.com/user-attachments/assets/144500df-0676-45e6-a8e2-d5c873ee66a6" />

# Result:

The system successfully detected and counted all coins in the given image.
