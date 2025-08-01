from PIL import Image
import numpy as np
import cv2
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
from scipy.ndimage.interpolation import map_coordinates
from scipy.ndimage.filters import gaussian_filter
import os
import random




def trim_white_background(image_path, output_path=None, tolerance=20, margin=0):
    """
    Rimuove lo sfondo bianco da un'immagine PNG.
    Assume che il carattere sia nero e lo sfondo bianco.

    Args:
        image_path (str): Il percorso del file immagine di input.
        output_path (str, optional): Il percorso dove salvare l'immagine ritagliata.
                                     Se None, sovrascrive l'immagine originale.
        tolerance (int): La tolleranza per considerare un pixel "bianco".
                         Un valore più alto include più tonalità vicine al bianco.
                         Utile per sfondi non perfettamente bianchi.
    """
    try:

        img = Image.open(image_path).convert("L")
        img_np = np.array(img)

        # Binarization using Otsu's method
        _, img_bin = cv2.threshold(img_np, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        im = Image.fromarray(img_bin)

        # im.show()

        # Ottieni i dati dei pixel
        datas = img.getdata()

        # Trova i limiti del contenuto (non-bianco)
        min_x, min_y = img.width, img.height
        max_x, max_y = 0, 0

        for y in range(img.height):
            for x in range(img.width):
                v = datas[y * img.width + x]
                
                # Controlla se il pixel è "non bianco" (o quasi bianco, in base alla tolleranza)
                is_white = (v > 255 - tolerance )
                
                if not is_white:
                    min_x = min(min_x, x)
                    min_y = min(min_y, y)
                    max_x = max(max_x, x)
                    max_y = max(max_y, y)

        # Aggiungi un piccolo margine, se desiderato, per evitare di tagliare il carattere
        min_x = max(0, min_x - margin)
        min_y = max(0, min_y - margin)
        max_x = min(img.width - 1, max_x + margin)
        max_y = min(img.height - 1, max_y + margin)
        
        # Se non è stato trovato alcun contenuto (immagine completamente bianca), non fare nulla
        if min_x > max_x or min_y > max_y:
            print(f"Nessun contenuto non-bianco trovato in {image_path}. Nessun ritaglio.")
            return

        # Ritaglia l'immagine
        cropped_img = img.crop((min_x, min_y, max_x + 1, max_y + 1)) # +1 perché crop è esclusivo per l'ultimo pixel

        # Salva l'immagine ritagliata
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cropped_img.save(output_path)
        else:
            cropped_img.save(image_path) # Sovrascrive l'originale

    except FileNotFoundError:
        print(f"Errore: Il file non è stato trovato a: {image_path}")
    except Exception as e:
        print(f"Si è verificato un errore durante l'elaborazione di {image_path}: {e}")


def skeletonize_image(image_path, output_path=None):
    """
    Binarizza un'immagine PNG (carattere nero su sfondo bianco) usando Otsu
    e poi la skeletonizza.

    Args:
        image_path (str): Il percorso del file immagine di input.
        output_path (str, optional): Il percorso dove salvare l'immagine skeletonizzata.
                                     Se None, sovrascrive l'immagine originale.
    """
    try:
        with Image.open(image_path).convert("L") as img_gray: # Converti in scala di grigi
            # Converti l'immagine PIL (scala di grigi) in un array NumPy
            image_np = np.array(img_gray)

            # Calcola la soglia di Otsu
            try:
                threshold = threshold_otsu(image_np)
            except ValueError:
                print(f"Attenzione: Immagine '{image_path}' potrebbe essere quasi vuota o uniforme. Usando soglia fissa 128.")
                threshold = 128 # Fallback

            # Binarizza l'immagine:
            binary_image = image_np < threshold

            # Esegui la skeletonizzazione
            skeleton = skeletonize(binary_image)

            # Converti lo scheletro (True/False) in un'immagine PIL in scala di grigi (0/255)
            skeleton_pil = Image.fromarray((skeleton * 255).astype(np.uint8))
            
            # Se vuoi lo scheletro bianco su sfondo nero (più comune per la visualizzazione)
            skeleton_pil = Image.fromarray((~skeleton * 255).astype(np.uint8)) # Usa ~ per invertire i booleani

            # Salva l'immagine skeletonizzata
            if output_path:
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                skeleton_pil.save(output_path)
            else:
                skeleton_pil.save(image_path) # Sovrascrive l'originale

    except FileNotFoundError:
        print(f"Errore: Il file non è stato trovato a: {image_path}")
    except Exception as e:
        print(f"Si è verificato un errore durante l'elaborazione di {image_path}: {e}")





class ElasticDistortion(object):
    """
    Applica la distorsione elastica a un'immagine.
    Basato sull'implementazione di Simard et al. (2003) per il riconoscimento di cifre scritte a mano.
    """
    def __init__(self, alpha, sigma, random_state=None):
        """
        Inizializza la trasformazione di distorsione elastica.

        Args:
            alpha (float): Fattore di scalatura della distorsione. Maggiore è il valore,
                           più intensa sarà la distorsione.
            sigma (float): Deviazione standard del filtro Gaussiano applicato ai campi di spostamento.
                           Determina la "fluidità" della distorsione.
            random_state (int, optional): Seed per il generatore di numeri casuali per riproducibilità.
        """
        self.alpha = alpha
        self.sigma = sigma
        self.random_state = random_state

    def __call__(self, img):
        """
        Applica la distorsione elastica all'immagine PIL.

        Args:
            img (PIL.Image): Immagine PIL da deformare.

        Returns:
            PIL.Image: Immagine deformata.
        """
        img_np = np.array(img.convert('L')) 
        
        if self.random_state is not None:
            np.random.seed(self.random_state)

        # Genera campi di spostamento casuali
        shape = img_np.shape
        dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), self.sigma, mode="constant", cval=0) * self.alpha
        dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), self.sigma, mode="constant", cval=0) * self.alpha

        # Crea le coordinate di output
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

        # Applica la mappatura dei pixel con interpolazione bilineare
        # mode='reflect' gestisce i bordi
        distorted_img_np = map_coordinates(img_np, indices, order=1, mode='reflect').reshape(shape)

        # Riconverti l'array NumPy deformato in immagine PIL
        distorted_img_pil = Image.fromarray(distorted_img_np.astype(np.uint8))

        return distorted_img_pil