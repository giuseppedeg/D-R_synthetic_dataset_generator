import os
from tqdm import tqdm
from img_utils import trim_white_background
import config as C

"""
The script remove all the background from the borders of the images of alphabet
"""


if __name__ == "__main__":

    letters_files = []
    for ch_dir in os.listdir(C.ALPHABET_FOLDER):
        if os.path.exists(os.path.join(C.ALPHABET_FOLDER, ch_dir, "shape")):
            for img in os.listdir(os.path.join(C.ALPHABET_FOLDER, ch_dir, "shape")):
                letters_files.append(os.path.join(C.ALPHABET_FOLDER, ch_dir, "shape", img))


    for letter in letters_files:
        output_file = os.path.join(os.path.dirname(os.path.dirname(letter)), "trim", os.path.basename(letter))

        trim_white_background(letter, output_file, tolerance=50) 

    print("Done!")