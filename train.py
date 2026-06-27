import cv2 
import os
import numpy as np
import random
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_IMG_DIR = os.path.join(BASE_DIR, "train_images")
TRAIN_MASK_DIR = os.path.join(BASE_DIR, "train_masks")

POP_SIZE = 40
GENERATIONS = 60
MUTATION_RATE = 0.2

def segment(image, genome):
    hmin, smin, vmin, hmax, smax, vmax = genome
    blur = cv2.GaussianBlur(image, (5,5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    lower = np.array([hmin, smin, vmin])
    upper = np.array([hmax, smax, vmax])

    mask = cv2.inRange(hsv, lower, upper)
    return mask


def iou(pred, gt):
    pred = pred > 0
    gt = gt > 0
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return inter / union if union != 0 else 0

def dice(pred, gt):
    pred = pred > 0
    gt = gt > 0
    inter = np.logical_and(pred, gt).sum()
    return (2 * inter) / (pred.sum() + gt.sum() + 1e-6)


def fitness(genome, images, masks):
    scores = []
    for img, gt in zip(images, masks):
        pred = segment(img, genome)

        iou_score = iou(pred, gt)
        dice_score = dice(pred, gt)
        
        score = 0.7 * iou_score + 0.3 * dice_score
        scores.append(score)

    return np.mean(scores)



def random_genome():
    h1, h2 = sorted([random.randint(0,179), random.randint(0,179)])
    s1, s2 = sorted([random.randint(0,255), random.randint(0,255)])
    v1, v2 = sorted([random.randint(0,255), random.randint(0,255)])
    return [h1,s1,v1,h2,s2,v2]

def error_percent(iou_score):
    return (1 - iou_score) * 100


def mutate(g):
    for i in range(6):
        if random.random() < MUTATION_RATE:
            g[i] += random.randint(-10,10)
    g[0] = np.clip(g[0],0,179)
    g[3] = np.clip(g[3],0,179)
    g[1:] = np.clip(g[1:],0,255)
    return g

img_files = sorted(os.listdir(TRAIN_IMG_DIR))
mask_files = sorted(os.listdir(TRAIN_MASK_DIR))


test_idx = 3   

train_imgs = []
train_masks = []

for i, fname in enumerate(img_files):
    if i != test_idx:
        train_imgs.append(cv2.imread(os.path.join(TRAIN_IMG_DIR, fname)))
        train_masks.append(cv2.imread(os.path.join(TRAIN_MASK_DIR, mask_files[i]), 0))

test_img = cv2.imread(os.path.join(TRAIN_IMG_DIR, img_files[test_idx]))
test_mask = cv2.imread(os.path.join(TRAIN_MASK_DIR, mask_files[test_idx]), 0)


population = [random_genome() for _ in range(POP_SIZE)]

for gen in range(GENERATIONS):

    scores = [(fitness(g, train_imgs, train_masks), g) for g in population]
    scores.sort(reverse=True, key=lambda x: x[0])

    best_score = scores[0][0]
    print(f"Gen {gen} | Fitness: {best_score:.4f}")

    new_pop = [scores[0][1]]  # elitism

    while len(new_pop) < POP_SIZE:
        p1 = random.choice(scores[:10])[1]
        p2 = random.choice(scores[:10])[1]
        child = [random.choice([a,b]) for a,b in zip(p1,p2)]
        child = mutate(child)
        new_pop.append(child)

    population = new_pop


best_genome = scores[0][1]

pred_test = segment(test_img, best_genome)
test_iou = iou(pred_test, test_mask)

print(f"\nFINAL TEST IoU: {test_iou:.4f}")

with open(os.path.join(BASE_DIR, "best_genome.pkl"), "wb") as f:
    pickle.dump(best_genome, f)

  