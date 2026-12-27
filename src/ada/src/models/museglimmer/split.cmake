# src/models/museglimmer/split.cmake - Muse Glimmer's layer split over several cards (split.hpp: the sizing and the model's
# hooks; split_forward.cpp: the run over the cards).
# Included by museglimmer.cmake.
target_sources(model_museglimmer PRIVATE src/models/museglimmer/split.cpp src/models/museglimmer/split_forward.cpp
  src/models/museglimmer/split_blas.cpp)
