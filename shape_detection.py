import cv2
import numpy as np

image = cv2.imread("test.jpg")

output = image.copy()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

kernel = np.ones((3,3), np.uint8)
thresh = cv2.dilate(thresh, kernel, iterations=2)
thresh = cv2.erode(thresh, kernel, iterations=1)

contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

def get_color_name(b, g, r):
    if r > 200 and g < 80 and b < 80:
        return "red"
    elif g > 200 and r < 80 and b < 80:
        return "green"
    elif b > 200 and r < 80 and g < 80:
        return "blue"
    elif r > 200 and g > 200 and b < 80:
        return "yellow"
    else:
        return None

detected_shapes = []

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 300:
        continue

    approx = cv2.approxPolyDP(cnt, 0.02*cv2.arcLength(cnt, True), True)
    x, y, w, h = cv2.boundingRect(approx)

    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, -1)
    mean_val = cv2.mean(image, mask=mask)
    color_name = get_color_name(mean_val[0], mean_val[1], mean_val[2])
    if color_name is None:
        continue

    shape_name = None
    sides = len(approx)

    if sides == 3:
        shape_name = "Triangle"
    elif sides == 4:
        aspect_ratio = float(w)/h
        if 0.9 <= aspect_ratio <= 1.1:
            shape_name = "Square"
        else:
            shape_name = "Rectangle"
    else:
        shape_name = "Circle"


    label = f"{color_name} {shape_name}"
    cv2.putText(output, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0,0,0), 3, cv2.LINE_AA)
    detected_shapes.append(label)

cv2.imwrite("output_filtered.jpg", output)

print(" Detected Shapes:")
for shape in detected_shapes:
    print(f" - {shape}")

print(f"\n Total Detected: {len(detected_shapes)}")
