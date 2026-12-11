"""detectron2 adapter: Mask2Former (and later Mask R-CNN) with the authors' training code.

``convert`` and ``upstream`` import neither detectron2 nor Mask2Former, so they are tested on
any machine. The other modules need detectron2 and the Mask2Former source.
"""
