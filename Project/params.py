# params.py

def get_w_for_dataset(dataset_id):
    """
    User-tuned w (estimated inlier ratio) per dataset.
    Fill these values manually after you test runtime + inlier ratio.
    """
    w = 0.70

    if dataset_id == 1:
        w = 0.70
    elif dataset_id == 2:
        w = 0.80
    elif dataset_id == 3:
        w = 0.60
    elif dataset_id == 4:
        w = 0.70
    elif dataset_id == 5:
        w = 0.70
    elif dataset_id == 6:
        w = 0.70
    elif dataset_id == 7:
        w = 0.70
    elif dataset_id == 8:
        w = 0.70
    elif dataset_id == 9:
        w = 0.70

    return w


def get_w_for_translation(dataset_id):
    """
    User-tuned w (estimated inlier ratio) for translation resectioning.
    Fill manually after testing.
    """
    w = 0.50  # default guess

    if dataset_id == 1:
        w = 0.40
    elif dataset_id == 2:
        w = 0.40
    elif dataset_id == 3:
        w = 0.50
    elif dataset_id == 4:
        w = 0.50
    elif dataset_id == 5:
        w = 0.50
    elif dataset_id == 6:
        w = 0.50
    elif dataset_id == 7:
        w = 0.50
    elif dataset_id == 8:
        w = 0.50
    elif dataset_id == 9:
        w = 0.50

    return w
