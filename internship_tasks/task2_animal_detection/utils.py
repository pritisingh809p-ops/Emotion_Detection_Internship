from io import BytesIO

def image_to_bytes(image):
    output = BytesIO()
    image.save(output, format="JPEG", quality=92)
    return output.getvalue()
