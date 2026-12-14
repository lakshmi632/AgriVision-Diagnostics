# Leaf Disease Classifier

Detects diseases in tomato and potato leaves using transfer learning (MobileNetV2).

## Train in Google Colab
1. Open a new notebook and choose Runtime > Change runtime type > GPU.
2. Upload `train.py` using the Files panel.
3. Run these in a cell:

```
!git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git
!python train.py
```

4. Download `model.keras` and `classes.json`.

## Run the app on your computer
Put `app.py`, `requirements.txt`, `model.keras` and `classes.json` in one folder, then:

```
pip install -r requirements.txt
streamlit run app.py
```

If the model fails to load, install the same TensorFlow version locally as Colab used
(`print(tf.__version__)` in Colab).

## Experiments
1. Baseline: `!python train.py --baseline`
2. Transfer learning: `!python train.py`
3. Real photos: put images in `field_photos/<class name>/`, then `python evaluate.py`

Compare the macro F1 of all three.

## Results
Add your test F1 score, confusion matrix and results on your own photos here.

## Limitations
- PlantVillage photos have plain backgrounds, so field photos will likely score worse.
- The same leaf may appear in several photos, so a random split can overstate accuracy.
- Any photo gets a leaf label, even if it is not a tomato or potato leaf.
