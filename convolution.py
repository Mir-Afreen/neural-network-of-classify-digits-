
import numpy as np

def convolution(image, filters, stride=1, padding=0):

    image_height, image_width = image.shape
    num_filters, kernel_height, kernel_width = filters.shape

    padded_image = np.pad(
        image,
        ((padding, padding), (padding, padding)),
        mode="constant"
    )

    output_height = (
        (image_height + 2 * padding - kernel_height) // stride
    ) + 1

    output_width = (
        (image_width + 2 * padding - kernel_width) // stride
    ) + 1

    output = np.zeros(
        (output_height, output_width, num_filters)
    )

    for f in range(num_filters):
        for i in range(output_height):
            for j in range(output_width):

                start_i = i * stride
                start_j = j * stride

                patch = padded_image[
                    start_i:start_i + kernel_height,
                    start_j:start_j + kernel_width
                ]

                output[i, j, f] = np.sum(
                    patch * filters[f]
                )

    return output
