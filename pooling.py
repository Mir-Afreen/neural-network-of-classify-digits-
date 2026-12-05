
import numpy as np

def max_pooling(activefxn, pool_size=2, stride=2):

    height, width, num_filters = activefxn.shape

    output_height = ((height - pool_size) // stride) + 1
    output_width = ((width - pool_size) // stride) + 1

    pooled_maps = np.zeros(
        (output_height, output_width, num_filters)
    )

    for f in range(num_filters):
        for i in range(output_height):
            for j in range(output_width):

                start_i = i * stride
                start_j = j * stride

                patch = activefxn[
                    start_i:start_i + pool_size,
                    start_j:start_j + pool_size,
                    f
                ]

                pooled_maps[i, j, f] = np.max(patch)

    return pooled_maps
