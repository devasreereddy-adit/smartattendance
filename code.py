import os
import face_recognition
from PIL import Image, ImageDraw, ImageFont


def get_image_files(folder_path):
    all_files = os.listdir(folder_path)
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
    return [f for f in all_files if f.lower().endswith(valid_extensions)]


def encode_faces_from_folder(folder_path):
    image_files = get_image_files(folder_path)
    known_face_encodings = []
    known_face_names = []
    face_counts = {}  # Dictionary to keep track of the number of images per person


    for image_file in image_files:
        image_path = os.path.join(folder_path, image_file)
       
        # Load the image
        image = face_recognition.load_image_file(image_path)
       
        # Find all face locations in the image
        face_locations = face_recognition.face_locations(image)
       
        # Find face encodings for each face in the image
        face_encodings = face_recognition.face_encodings(image, face_locations)
       
        for encoding in face_encodings:
            known_face_encodings.append(encoding)
           
            # Use image filename without extension as a name
            name = os.path.splitext(image_file)[0]
            known_face_names.append(name)
           
            # Increment the count for the person
            if name in face_counts:
                face_counts[name] += 1
            else:
                face_counts[name] = 1


    return known_face_encodings, known_face_names, face_counts


def remove_file_extensions(file_names):
    # Use list comprehension to remove extensions
    names_without_extensions = [os.path.splitext(name)[0] for name in file_names]
    return names_without_extensions


# Load the group image
all_image = face_recognition.load_image_file("group_input.jpg")


# Find all face locations and encodings in the group image
face_loc = face_recognition.face_locations(all_image)
face_encodings = face_recognition.face_encodings(all_image, face_loc)


# Encode faces from the folder
folder_path = 'photos'
known_face_encodings, known_face_names, face_counts = encode_faces_from_folder(folder_path)
names_without_extensions = remove_file_extensions(known_face_names)


# Create a PIL Image object for drawing
pil_image = Image.fromarray(all_image)
draw = ImageDraw.Draw(pil_image)


# Load a font
try:
    font = ImageFont.truetype("arial.ttf", size=24)
except IOError:
    font = ImageFont.load_default()
   
present = []


# Loop over each face found in the group image
for i in range(len(face_loc)):
    matches = face_recognition.compare_faces(known_face_encodings, face_encodings[i], tolerance=0.35)
                   
    for j in range(len(names_without_extensions)):                    
        if matches[j] == True:
            person_name = names_without_extensions[j]
            present.append(person_name)
           
            # Draw a rectangle around the matched face
            top, right, bottom, left = face_loc[i]
            draw.rectangle(((left, top), (right, bottom)), outline=(0, 0, 255), width=2)


            # Label the face with the name and the count of training images
            label = f"{person_name} ({face_counts[person_name]} images)"
           
            # Calculate text size and position
            text_bbox = draw.textbbox((left, top), label, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            text_x = (left + right - text_width) / 2
            text_y = (top + bottom - text_height) / 2


            # Draw text with a large font
            draw.text((text_x, text_y), label, fill=(0, 255, 0), font=font)


            # Remove the matched encoding and name
            known_face_encodings.pop(j)
            names_without_extensions.pop(j)
            matches.pop(j)
            break


# Show the image
pil_image.show()


# Print the names of the people found
print(present)
print(len(present))