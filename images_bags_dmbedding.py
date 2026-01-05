import os
import clip
import torch
import numpy as np
from PIL import Image

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# ----------------------------------------------
# 1. Generate CLIP embedding for an image
# ----------------------------------------------
def get_clip_embedding(image_path: str):
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model.encode_image(image)
        embedding /= embedding.norm(dim=-1, keepdim=True)  # normalize

    return embedding.cpu().numpy()[0]


# ----------------------------------------------
# 2. Cosine similarity
# ----------------------------------------------
def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ----------------------------------------------
# 3. Load all stored bag images and embed them
# ----------------------------------------------
def load_stored_bag_embeddings(folder_path="bags"):
    embeddings = {}
    for file in os.listdir(folder_path):
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(folder_path, file)
            print(f"Embedding stored bag: {file}")
            embeddings[file] = get_clip_embedding(img_path)
    return embeddings


# ----------------------------------------------
# 4. Compare user image with stored images
# ----------------------------------------------
def match_bag(user_image_path, stored_embeddings, threshold=0.80):
    user_emb = get_clip_embedding(user_image_path)
  
    best_match = None
    best_score = 0

    for filename, emb in stored_embeddings.items():
        score = cosine_similarity(user_emb, emb)
        print(f"Similarity with {filename}: {score}")

        if score > best_score:
            best_score = score
            best_match = filename

    if best_score >= threshold:
        return True, best_match, best_score

    return False, None, best_score


# ----------------------------------------------
# 5. MAIN EXECUTION (example)
# ----------------------------------------------
if __name__ == "__main__":
    # folder containing stored bag images
    stored_embeddings = load_stored_bag_embeddings("bags")

    user_image = "/Users/eng.amralaa/StudioProjects/ejad_projects/bags/images-5-removebg-preview.png"   # path to user's uploaded image

    found, match, score = match_bag(user_image, stored_embeddings)

    print("------------------------------------------------")
    if found:
        print(f"🎉 Bag FOUND → matches: {match}")
        print(f"Similarity score: {score}")
    else:
        print("❌ Bag NOT found in stored list")
        print(f"Best similarity score: {score}")
