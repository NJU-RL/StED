from dataclasses import replace

from sted_robotwin.value import q_server
from sted_robotwin.value.dataset import _normalize_raw_image, _resize_raw_image

class TrainingImageScorer(q_server.QBatchScorer):
    def score_candidates(self, observation, candidates):
        images = {
            name: _resize_raw_image(_normalize_raw_image(image), 224)
            for name, image in observation.images.items()
        }
        return super().score_candidates(replace(observation, images=images), candidates)

if __name__ == "__main__":
    q_server.QBatchScorer = TrainingImageScorer
    q_server.main()
