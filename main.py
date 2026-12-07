
import cv2
import pytesseract
import re

from pytesseract import Output

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_text(image_path):

    # 1. Read image
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError("Image not found!")

    # 2. Resize image
    height, width = image.shape[:2]

    scale = max(2, 1800 / width)

    image = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    # 3. Grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # 4. Improve contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # 5. OCR configuration
    config = "--oem 3 --psm 11"

    # 6. Get OCR data with confidence
    data = pytesseract.image_to_data(
        enhanced,
        config=config,
        lang="eng",
        output_type=Output.DICT
    )

    # 7. Filter unwanted text
    lines = {}

    for i, word in enumerate(data["text"]):

        word = word.strip()

        if not word:
            continue

        try:
            confidence = float(data["conf"][i])
        except ValueError:
            continue

        # Remove low-confidence words
        if confidence < 55:
            continue

        # Remove unwanted symbols
        if not re.search(r"[a-zA-Z0-9]", word):
            continue

        # Remove isolated single characters
        if len(word) == 1 and not word.isdigit():
            continue

        # Group words by their text line
        key = (
            data["block_num"][i],
            data["par_num"][i],
            data["line_num"][i]
        )

        lines.setdefault(key, []).append(word)

    # 8. Build final text
    result = []

    for words in lines.values():
        result.append(" ".join(words))

    return "\n".join(result)


# Run OCR
text = extract_text("coco.jpg")

print(text)
