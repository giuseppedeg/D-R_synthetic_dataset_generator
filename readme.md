# D\&R Synthetic Dataset Generator

This repository contains Python code for generating synthetic documents with **character-level annotations**.

![1754063230316](image/readme/1754063230316.png)

## Environment Setup

Before proceeding, make sure you have installed all required Python packages:

```bash
pip install -r requirements.txt
```

## Preparing the Data for Generation

The system can generate images using any alphabet. However, it is important to provide **example images for every character** in the target alphabet.

1. Inside the `data` folder, create a new folder named after your alphabet (e.g., `gortina`).
2. Inside this alphabet folder, create one subfolder for each character.
3. Each character folder must contain a subfolder called `shape` with example images of the character.

> **Note:** If you use PNG images with a transparent background, the generated documents will look more realistic.

Example structure:

![1754063590708](image/readme/1754063590708.png)

After preparing the alphabet folder, set the path in the `config.py` file by updating the `ALPHABET_FOLDER` constant:

```python
ALPHABET_FOLDER = "data/gortina"
```

---

To generate **skeletonized** or **trimmed** versions of your character images, you can use the following scripts:

```bash
python shrink_letters.py
```

```bash
python skeletonise_letters.py
```

## Generating Synthetic Documents

You are now ready to generate synthetic documents.

The main script for document generation is `00_generates_docs.py`

At the beginning of this file, you’ll find several parameters that control the generation process. You can modify these settings to customize the generated documents according to your needs.

Once the configuration is set, run the script:

```bash
python 00_generates_docs.py
```


