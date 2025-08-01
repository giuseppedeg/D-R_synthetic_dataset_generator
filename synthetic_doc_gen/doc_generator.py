import os
import random
import math
from itertools import cycle
from PIL import Image, ImageDraw
from scipy.ndimage.filters import gaussian_filter
from scipy.ndimage.interpolation import map_coordinates
import numpy as np
from datetime import datetime




class SyDocGen:
    IMAGES_FOLDER = "trim" # "skeleton"

    def __init__(self, 
                 alphabet_path, 
                 min_col=1,
                 max_col=2,
                 min_rgrp=1,
                 max_rgrp=1,
                 padding_TB_min=10,
                 padding_LR_min=10,
                 padding_TB_max=20,
                 padding_LR_max=20,
                 column_space=25,
                 rgrp_space=25,
                 var_col_rgrp_space=0.5,
                 h_character_space=10,
                 v_character_space=10,
                 var_space_perc=.2,
                 mean_height_char=[20],
                 var_pos_char=0.1,
                 var_size_char=0.1,
                 elastic_dist_min_alpha=20,
                 elastic_dist_max_alpha=30,
                 elastic_dist_min_sigma=2,
                 elastic_dist_max_sigma=4,
                 rotation_degree=10,
                 min_doc_height=1500,
                 min_doc_width=800,
                 max_perc=.3,
                 seed=42) -> None:

        self.alphabet_path = alphabet_path
        self.alphabet = os.listdir(alphabet_path)

        self.categories_cod = {}
        self.categories_dec = {}

        for id,ch in enumerate(self.alphabet):
            self.categories_cod[ch] = id + 1
            self.categories_dec[id + 1] = ch

        self.min_col = min_col
        self.max_col = max_col
        self.min_rgrp = min_rgrp
        self.max_rgrp = max_rgrp

        self.column_space = column_space
        self.rgrp_space = rgrp_space
        self.var_col_rgrp_space = var_col_rgrp_space

        self.h_character_space = h_character_space
        self.v_character_space = v_character_space
        self.var_space_perc = var_space_perc

        self.elastic_dist_min_alpha = elastic_dist_min_alpha
        self.elastic_dist_max_alpha = elastic_dist_max_alpha
        self.elastic_dist_min_sigma = elastic_dist_min_sigma
        self.elastic_dist_max_sigma = elastic_dist_max_sigma

        self.rotation_degree = rotation_degree

        self.padding_TB_min = padding_TB_min
        self.padding_LR_min = padding_LR_min
        self.padding_TB_max = padding_TB_max
        self.padding_LR_max = padding_LR_max

        self.mean_height_char = mean_height_char
        self.var_pos_char = var_pos_char
        self.var_size_char = var_size_char

        self.min_doc_height = min_doc_height
        self.max_doc_height = min_doc_height + int(min_doc_height * max_perc)
        self.min_doc_width = min_doc_width
        self.max_doc_width = min_doc_width + int(min_doc_width * max_perc)

        self.seed = seed
        random.seed(seed)
        np.random.seed(self.seed)


    def get_categories(self):
        cat = []
        
        for ch_id, ch in self.categories_dec.items():
           cat.append({
               "id": ch_id,
               "name": ch
           })
        
        return  cat


    def generate_random_text_uniform_frequency(self, length: int) -> str:
        """
        Generates a random text string where every character of the alphabet has the same average frequency.

        Args:
            length (int): length of the string to generate

        Returns:
            str: the generated string of thext.
        """
        if length <= 0:
            return []

        generated_text_list = []
        for _ in range(length):
            random_char = random.choice(self.alphabet) # random.choiche uses a uniform distribution
            generated_text_list.append(random_char)

        # return "".join(generated_text_list)
        return generated_text_list
        

    def get_character_img(self, char_path, char_height):
        char_img = Image.open(char_path).convert("RGBA")
        curr_alpha = random.randint(self.elastic_dist_min_alpha, self.elastic_dist_max_alpha)
        curr_sigma = random.randint(self.elastic_dist_min_sigma, self.elastic_dist_max_sigma)
        char_img = self.add_ElasticDistortion(char_img, alpha=curr_alpha, sigma=curr_sigma)
        char_img = self.make_white_transparent(char_img)
        char_img = self.rotate_image_randomly(char_img, max_abs_angle=self.rotation_degree)
        char_h = char_height + random.randint(0, int(char_height*self.var_size_char))*random.randint(-1, 1)
        new_size = (int(char_img.width * (char_h / char_img.height)), char_h)
        char_img = char_img.resize(new_size)

        return char_img


    def generate_doc(self, bkg_color=(255,255,255,255), box_padding=10, draw_ann=False):
        char_h = random.choice(self.mean_height_char)
        
        width = random.randrange(self.min_doc_width, self.max_doc_width)
        height = random.randrange(self.min_doc_height, self.max_doc_height)

        gen_img = Image.new("RGBA", (width, height), bkg_color)
        img_d = ImageDraw.Draw(gen_img)  

        # Layout
        n_colomn = random.randrange(self.min_col, self.max_col+1)
        n_rgrp = random.randrange(self.min_rgrp, self.max_rgrp+1)

        padding_top = random.randrange(self.padding_TB_min, self.padding_TB_max)
        padding_bottom = random.randrange(self.padding_TB_min, self.padding_TB_max)
        padding_left = random.randrange(self.padding_LR_min, self.padding_LR_max)
        padding_right = random.randrange(self.padding_LR_min, self.padding_LR_max)

        spc_column = self.column_space + random.randint(0, int(self.column_space*self.var_col_rgrp_space))*random.randint(-1, 1)
        spc_rgrp = self.rgrp_space + random.randint(0, int(self.rgrp_space*self.var_col_rgrp_space))*random.randint(-1, 1)

        text_areas = []

        main_text_area = [padding_left, padding_top, width-padding_left-padding_right, height-padding_top-padding_bottom]  # [x, y, width, height]

        text_area_width = int((main_text_area[2] -spc_column*(n_colomn-1))/n_colomn)
        text_area_height = int((main_text_area[3] -spc_rgrp*(n_rgrp-1))/n_rgrp)

        for c in range(n_colomn):
            for r in range(n_rgrp):
                text_areas.append([padding_left+c*text_area_width+c*spc_column,
                                   padding_top+r*text_area_height+r*spc_rgrp,
                                   text_area_width,
                                   text_area_height])


        ### generate bb for characters

        # generate randon uniform text       
        extimated_char_len = 0
        for t_area in text_areas:
            width = t_area[2]
            height = t_area[3]

            n_rows = math.floor(height / (char_h + self.v_character_space)) 
            n_cols = math.floor(width / (char_h + self.h_character_space)) 

            extimated_char_len += n_rows * n_cols
        
        random_text = self.generate_random_text_uniform_frequency(extimated_char_len)
        random_text = cycle(random_text)

        # genrerate BBs
        annotation_chars = []
        # init char sequence
        char = next(random_text)
        char_path = os.path.join(self.alphabet_path, char, self.IMAGES_FOLDER)
        char_img_name = random.choice(os.listdir(char_path))
        char_path = os.path.join(char_path, char_img_name)

        char_img = self.get_character_img(char_path, char_h)

        for t_area in text_areas:
            width = t_area[2]
            height = t_area[3]

            n_rows = math.floor(height / (char_h + self.v_character_space)) 

            for r in range(n_rows):
                char_covered = 0
                # while (char_in_line+1)*(char_h+self.h_character_space) < width:
                while char_covered + char_img.size[0] < width:                   

                    char_space = self.h_character_space + random.randint(0, int(self.h_character_space*self.var_size_char))*random.randint(-1, 1) if char_covered > 0 else 0
                    bb = [
                        #t_area[0] + char_in_line*(char_h+self.h_character_space) + random.randint(0, int(char_h*self.var_pos_char))*random.randint(-1, 1),
                        t_area[0] + char_covered + char_space + random.randint(0, int(char_img.size[0]*self.var_pos_char))*random.randint(-1, 1),
                        t_area[1] + r*(self.v_character_space + char_h) + random.randint(0, int(char_img.size[1]*self.var_pos_char))*random.randint(-1, 1),
                        char_img.size[0],
                        char_img.size[1]]
                    
                    annotation_chars.append({
                        "bounding-box": [bb[0]-box_padding, bb[1]-box_padding, bb[2]+2*box_padding, bb[3]+2*box_padding],
                        "id_annotation": self.categories_cod[char]
                    })

                    gen_img.paste(char_img, (bb[0], bb[1]), char_img)

                    char_covered = bb[0] + bb[2] - t_area[0]
                    char = next(random_text)
                    char_path = os.path.join(self.alphabet_path, char, self.IMAGES_FOLDER)
                    char_img_name = random.choice(os.listdir(char_path))
                    char_path = os.path.join(char_path, char_img_name)
                    char_img = self.get_character_img(char_path, char_h)

        if draw_ann:
            for rect in text_areas:
                img_d.rectangle([rect[0], rect[1], rect[0]+rect[2], rect[1]+rect[3]], outline ="red")

            freq_ch = {}
            for ann in annotation_chars:
                rect = ann["bounding-box"]
                img_d.rectangle([rect[0], rect[1], rect[0]+rect[2], rect[1]+rect[3]], outline ="blue")
                img_d.text((rect[0], rect[1]), str(ann["id_annotation"]), align ="left") 
                freq_ch.setdefault(ann["id_annotation"], []).append(0)

            # print(f"Num characters {len(annotation_chars)}")
            # for ch, lis in freq_ch.items():
            #     print(f"{ch}: {len(lis)}")
    
        return gen_img, text_areas, annotation_chars
    

    def make_white_transparent(self, image, tolerance: int = 100):
        """
        Transforms white (or near-white) pixels in an image to transparent pixels.

        Args:
            image (PIL image): The input image 
            tolerance (int): An integer from 0 to 255. Pixels with R, G, B values
                            all greater than (255 - tolerance) will be made transparent.
                            A higher tolerance makes more "off-white" pixels transparent.
                            Default is 10, meaning pixels with R, G, B > 245 will be transparent.
        """

        datas = image.getdata()
        new_datas = []
        
        # Define the threshold for "white"
        white_threshold = 255 - tolerance

        for item in datas:
            # Check if the pixel is white (or very close to white)
            # item[0] is Red, item[1] is Green, item[2] is Blue
            if item[0] >= white_threshold and item[1] >= white_threshold and item[2] >= white_threshold:
                new_datas.append((255, 255, 255, 0)) 
            else:
                new_datas.append(item) 
        image.putdata(new_datas)

        return image
    

    def add_ElasticDistortion(self, image, alpha=20, sigma=3):
        """
        Applica la distorsione elastica all'immagine PIL.

        Args:
            img (PIL.Image): Immagine PIL da deformare.

        Returns:
            PIL.Image: Immagine deformata.
        """
        img_np = np.array(image.convert('L')) 
        
        # Genera campi di spostamento casuali
        shape = img_np.shape
        dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
        dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha

        # Crea le coordinate di output
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

        # Applica la mappatura dei pixel con interpolazione bilineare
        # mode='reflect' gestisce i bordi
        distorted_img_np = map_coordinates(img_np, indices, order=1, mode='reflect').reshape(shape)

        # Riconverti l'array NumPy deformato in immagine PIL
        distorted_img_pil = Image.fromarray(distorted_img_np.astype(np.uint8))

        return distorted_img_pil.convert("RGBA")
    

    def rotate_image_randomly(
        self,
        image: Image,
        max_abs_angle: float = 20,
        expand: bool = True,
        fill_color: tuple = (255, 255, 255, 0)
    ):
        """
        Rotates an image by a random degree within the range [-max_abs_angle, +max_abs_angle].

        Args:
            image (str): The input image.
            max_abs_angle (float): The maximum absolute angle (in degrees) for rotation.
                                The image will be rotated by a random angle between
                                -max_abs_angle and +max_abs_angle.
            expand (bool): If True, the output image will be expanded to make it large enough
                        to hold the entire rotated image. If False, the rotated image
                        might be clipped. Defaults to True.
            fill_color (tuple): The color to use for the areas exposed by the rotation
                                (if `expand` is True). Defaults to transparent (255, 255, 255, 0).
                                If the image has an alpha channel, this can be an RGBA tuple.
        """
        if not (0 <= max_abs_angle <= 360):
            raise ValueError("max_abs_angle must be between 0 and 360 degrees.")

        # Generate a random angle within the specified range
        rotation_angle = random.uniform(-max_abs_angle, max_abs_angle)

        # Perform the rotation
        # resample=Image.BICUBIC (or Image.BILINEAR) for smoother results
        rotated_img = image.rotate(rotation_angle, expand=expand, fillcolor=fill_color, resample=Image.BICUBIC)

        return rotated_img
    
    
    def add_salt_and_pepper(self, image, probability=0.01):
        """
        Adds salt-and-pepper noise to an image.

        Args:
            image (PIL image): The input image.
            probability (float): The probability (between 0.0 and 1.0) that any
                                given pixel will be affected by noise. A higher
                                probability means more noise.
        """
        image =self.add_or_salt_or_pepper(image, probability=probability/2, color=(255,255,255,255))
        image =self.add_or_salt_or_pepper(image, probability=probability/2, color=(0,0,0,255))
        return image
    

    def add_or_salt_or_pepper(self, image, probability=0.01, color=(255, 255, 255, 255)):
        if not (0.0 <= probability <= 1.0):
            raise ValueError("Probability must be between 0.0 and 1.0.")

        width, height = image.size
        pixels = image.load() 

        for x in range(width):
            for y in range(height):
                if random.random() < probability:
                    # If a random number is less than probability, add noise
                    pixels[x, y] = color
                   
        return image
    

    def add_horizontal_black_lines_noise(
        self,
        image: Image,
        num_lines: int = 1,
        min_thickness: int = 1,
        max_thickness: int = 3,
        min_line_length_ratio: float = 0.5, # Minimum ratio of image width for line length
        max_line_length_ratio: float = 1.0, # Maximum ratio of image width for line length
    ):
        """
        Adds random horizontal black lines as noise to an image.

        Args:
            image (PIL Image): The input image.
            output_path (str): The path where the noisy image will be saved.
            num_lines (int): The number of horizontal black lines to add.
            min_thickness (int): Minimum thickness (height in pixels) of each line.
            max_thickness (int): Maximum thickness (height in pixels) of each line.
            min_line_length_ratio (float): Minimum ratio of the image width for the line length (0.0 to 1.0).
            max_line_length_ratio (float): Maximum ratio of the image width for the line length (0.0 to 1.0).
        """
        if not (0.0 <= min_line_length_ratio <= 1.0) or not (0.0 <= max_line_length_ratio <= 1.0) or \
        min_line_length_ratio > max_line_length_ratio:
            raise ValueError("Line length ratios must be between 0.0 and 1.0, and min_ratio <= max_ratio.")
        if min_thickness <= 0 or max_thickness <= 0 or min_thickness > max_thickness:
            raise ValueError("Thickness values must be positive, and min_thickness <= max_thickness.")


        draw = ImageDraw.Draw(image)
        width, height = image.size

        for _ in range(num_lines):
            # Randomly determine line thickness
            line_thickness = random.randint(min_thickness, max_thickness)

            # Randomly determine Y position for the line
            y_position = random.randint(0, height - line_thickness)

            # Randomly determine line length and starting X position
            actual_min_length = int(width * min_line_length_ratio)
            actual_max_length = int(width * max_line_length_ratio)
            
            if actual_min_length > actual_max_length: # Handle cases where ratios are very small for small images
                actual_min_length = actual_max_length
            
            line_length = random.randint(actual_min_length, actual_max_length)
            
            # Ensure line_length is at least 1 pixel
            if line_length < 1:
                line_length = 1

            # Random start X position, ensuring the line ends within the image
            start_x = random.randint(0, width - line_length)
            end_x = start_x + line_length -1 

            # Draw the black line (rectangle)
            draw.rectangle([start_x, y_position, end_x, y_position + line_thickness - 1], fill=(0, 0, 0))

        return image
    

    def add_vertical_black_lines_noise(
        self,
        image: Image,
        num_lines: int = 1,
        min_thickness: int = 1,
        max_thickness: int = 3,
        min_line_length_ratio: float = 0.5, # Minimum ratio of image height for line length
        max_line_length_ratio: float = 1.0, # Maximum ratio of image height for line length
    ):
        """
        Adds random vertical black lines as noise to an image.

        Args:
            image (PIL Image): The input image.
            output_path (str): The path where the noisy image will be saved.
            num_lines (int): The number of horizontal black lines to add.
            min_thickness (int): Minimum thickness (height in pixels) of each line.
            max_thickness (int): Maximum thickness (height in pixels) of each line.
            min_line_length_ratio (float): Minimum ratio of the image height for the line length (0.0 to 1.0).
            max_line_length_ratio (float): Maximum ratio of the image height for the line length (0.0 to 1.0).
        """
        if not (0.0 <= min_line_length_ratio <= 1.0) or not (0.0 <= max_line_length_ratio <= 1.0) or \
        min_line_length_ratio > max_line_length_ratio:
            raise ValueError("Line length ratios must be between 0.0 and 1.0, and min_ratio <= max_ratio.")
        if min_thickness <= 0 or max_thickness <= 0 or min_thickness > max_thickness:
            raise ValueError("Thickness values must be positive, and min_thickness <= max_thickness.")


        draw = ImageDraw.Draw(image)
        width, height = image.size

        for _ in range(num_lines):
            # Randomly determine line thickness
            line_thickness = random.randint(min_thickness, max_thickness)

            # Randomly determine Y position for the line
            x_position = random.randint(0, width - line_thickness)

            # Randomly determine line length and starting X position
            actual_min_length = int(height * min_line_length_ratio)
            actual_max_length = int(height * max_line_length_ratio)
            
            if actual_min_length > actual_max_length: # Handle cases where ratios are very small for small images
                actual_min_length = actual_max_length
            
            line_length = random.randint(actual_min_length, actual_max_length)
            
            # Ensure line_length is at least 1 pixel
            if line_length < 1:
                line_length = 1

            # Random start X position, ensuring the line ends within the image
            start_y = random.randint(0, height - line_length)
            end_y = start_y + line_length -1 

            # Draw the black line (rectangle)
            draw.rectangle([x_position, start_y, x_position + line_thickness - 1, end_y], fill=(0, 0, 0))

        return image
    

    def add_random_black_spots_noise(
        self,
        image: Image,
        num_spots: int = 5,
        min_radius: int = 1,
        max_radius: int = 5
    ):
        """
        Adds random black circular spots as noise to an image.

        Args:
            image (PIL Image): The input image.
            num_spots (int): The number of black spots to add.
            min_radius (int): Minimum radius (in pixels) of each circular spot.
            max_radius (int): Maximum radius (in pixels) of each circular spot.
        """
        if min_radius <= 0 or max_radius <= 0 or min_radius > max_radius:
            raise ValueError("Radius values must be positive, and min_radius <= max_radius.")


        draw = ImageDraw.Draw(image)
        width, height = image.size

        for _ in range(num_spots):
            # Randomly determine the radius of the spot
            radius = random.randint(min_radius, max_radius)

            # Randomly determine the center coordinates of the spot
            center_x = random.randint(radius, width - radius - 1)
            center_y = random.randint(radius, height - radius - 1)

            # Calculate the bounding box for the circle
            x1 = center_x - radius
            y1 = center_y - radius
            x2 = center_x + radius
            y2 = center_y + radius

            # Draw the black ellipse (which is a circle if width == height)
            draw.ellipse([x1, y1, x2, y2], fill=(0, 0, 0)) # Fill with black

        return image




def create_COCO_json(images, categories, annotations, lincenses=None):

    info = {
        "version": 0,
        "description": "",
        "date_created": datetime.today().strftime('%Y-%m-%d__%H:%M:%S')
    }

    if lincenses is None:
        licenses = [{
            "id": 0,
            "name": "__LICENZENAME__",
            "url": "__LICENZEURL__"
        }]
    
    all_id_ann = 0
    all_imgs = []
    all_annotations = []
    for id_img in images:
        img = images[id_img]

        ann = annotations[id_img]

        corrent_anns = []
        for id_ann, a in enumerate(ann, start=all_id_ann):
            corrent_anns.append({
                "id": id_ann,
                "image_id": id_img,
                "category_id": a['id_annotation'],
                "bbox": a['bounding-box'],
                "area": a['bounding-box'][2] * a['bounding-box'][3],
                "score": 1
            })

        all_id_ann += len(ann)

        all_imgs.append(img)
        all_annotations.extend(corrent_anns)


    coco = {
        "info": info,
        "licenses": licenses,
        "categories": categories,
        "images": all_imgs,
        "annotations": all_annotations
    }

    return coco