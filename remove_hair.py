import cv2


def remove_hair(image):
    """Hair removal: resize to 512 x 512, crop 20 pixels from each border, black-hat filter, thresholding and
    Fast Marching inpainting, resize to 256 x 256."""
    image = cv2.resize(image, (512, 512))
    cropping_nbr = 20
    img = image[cropping_nbr:image.shape[0] - cropping_nbr, cropping_nbr:image.shape[1] - cropping_nbr]
    grayScale = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(1, (9, 9))
    blackhat = cv2.morphologyEx(grayScale, cv2.MORPH_BLACKHAT, kernel)
    bhg = cv2.GaussianBlur(blackhat, (3, 3), cv2.BORDER_DEFAULT)
    ret, mask = cv2.threshold(bhg, 10, 255, cv2.THRESH_BINARY)
    dst = cv2.inpaint(img, mask, 6, cv2.INPAINT_TELEA)
    dst = cv2.resize(dst, (256, 256))
    return dst
