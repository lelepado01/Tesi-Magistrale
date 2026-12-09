
import numpy as np
from scipy.stats import shapiro

class CycloneAccuracyMetric(): 

    def __init__(self, threshold=0.9):
        self.total_distance = 0
        self.true_positives = 0
        self.true_negatives = 0
        self.false_positives = 0
        self.false_negatives = 0

        self.alpha = 0.008
        self.noise_threshold = threshold
        self.mean_pvalue = 0

    def reset(self): 
        self.total_distance = 0
        self.true_positives = 0
        self.true_negatives = 0
        self.false_positives = 0
        self.false_negatives = 0

    def calculate_distance(self, storm_center_t, storm_center_o):
        if storm_center_t is None or storm_center_o is None:
            return None
        # calculate distance between centers
        return np.linalg.norm(storm_center_t - storm_center_o)

    def target_contains_storm(self, patch): 
        # target contains a storm if at least one pixel is not 0.0
        return patch.max() > 0.0

    def get_storm_center(self, patch):
        # if patch is target return max, which is the center
        if self.target_contains_storm(patch):
            idx = np.unravel_index(np.argmax(patch.detach().numpy()), patch.shape)
            row_index, column_index = idx
            return np.array([row_index, column_index])
        
        # remove noise values below threshold from 32x32 patch
        patch[patch < self.noise_threshold] = 0.0
        # get indices of all values above threshold
        indices = np.argwhere(patch > self.noise_threshold)

        # if no values above threshold, return None
        if indices.shape[0] == 0:
            return None
        
        # get weights of all values above threshold
        weights = patch[indices[:, 0], indices[:, 1]]
        
        # get center of storm
        center = np.average(indices, axis=0, weights=weights)
        return center 

    def patch_has_gaussian(self, patch): 
        patch = patch.detach().numpy()

        # average values over x axis
        patch_x = np.average(patch, axis=0)
        # average values over y axis
        patch_y = np.average(patch, axis=1)

        # test if pdfs in patch_x and patch_y are gaussian
        _, p_value_x = shapiro(patch_x)
        _, p_value_y = shapiro(patch_y)

        p_value = (p_value_x + p_value_y) / 2
        # Check if the p-value is less than the significance level
        self.mean_pvalue += p_value
        return p_value > self.alpha


    def update(self, patch, target): 
        if self.target_contains_storm(target): 
            storm_center_t = self.get_storm_center(target.squeeze())
            storm_center_o = self.get_storm_center(patch)
            if storm_center_o is None or not self.patch_has_gaussian(patch):
                self.false_negatives += 1
                return
            dist = self.calculate_distance(storm_center_t, storm_center_o)
            if dist is None:
                self.false_negatives += 1
                return
            self.total_distance += dist
            self.true_positives += 1
        else: 
            if self.patch_has_gaussian(patch):
                self.false_positives += 1
            else:
                self.true_negatives += 1


    def get_distance(self):
        if self.true_positives == 0:
            return 0
        return self.total_distance / self.true_positives


    def get_confusion_matrix(self):
        print("Mean p-value:", self.mean_pvalue / (self.true_positives + self.false_negatives))
        return np.array([
            [self.true_positives, self.false_positives],
            [self.false_negatives, self.true_negatives]
        ])

  
    def get_accuracy(self):
        return (self.true_positives + self.true_negatives) / (self.true_positives + self.true_negatives + self.false_positives + self.false_negatives)
