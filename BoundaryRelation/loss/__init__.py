def matching_loss(scores, gt):
    """단일 이미지 쌍의 positive NLL. 미표기 keypoint는 negative로 간주하지 않는다."""
    if not gt.numel():
        raise ValueError('No positive matches')
    i, j = gt[0].unbind(-1)
    return -scores[0, i, j].mean()
