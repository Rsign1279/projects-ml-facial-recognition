# Face, eye and number-plate detection (Projects copy)

OpenCV Haar cascade detection notebook.

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Rsign1279/projects-ml-facial-recognition.git
cd projects-ml-facial-recognition
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
jupyter notebook FacialDetection.ipynb
python run_webcam.py
```

## Notes

- Sample photos are used for demonstration only and belong to their respective owners.
- `run_webcam.py` is a YOLO can/bottle classifier script: edit `MODEL_PATH` to point at your weights.

## Files

- `FacialDetection.ipynb`
- `Images/CatImage.jpg`
- `Images/Denis_Mukwege.jpg`
- `Images/DogImage.jpg`
- `Images/Ispeed.jpeg`
- `Images/Lebron.jpeg`
- `Images/Messi.jpeg`
- `Images/Nadia_Murad.jpg`
- `Images/car.jpeg`
- `Images/cars.jpeg`
- `Images/images.jpeg`
- `Images/ishowspeedddd.jpeg`
- `Images/lamboo.jpg`
- `Images/messiRon.jpeg`
- `Images/plate.jpg`
- `Images/qXeBcOt.jpg`
- `Images/ronmessi.jpeg`
- `Images/solvay_conference.jpg`
- `README.md`
- `haarcascade_eye.xml`
- `haarcascade_frontalface_default.xml`
- `haarcascade_russian_plate_number.xml`
- `requirements.txt`
- `run_webcam.py`
