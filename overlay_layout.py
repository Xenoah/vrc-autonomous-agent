"""Reference-style local overlay: class colors, actual measured status, no fake confidence."""
import math
COLORS={"avatar":"#00e5ff","navigation_sign":"#ffe500","vending_machine":"#37f000","door":"#37f000","bench":"#37f000","sofa":"#37f000","object":"#37f000","obstacle":"#ff8060","unknown":"#adbac4"}
LABELS={"avatar":"\u30a2\u30d0\u30bf\u30fc","navigation_sign":"\u6848\u5185\u677f","vending_machine":"\u81ea\u8ca9\u6a5f","door":"\u30c9\u30a2","bench":"\u30d9\u30f3\u30c1","sofa":"\u30bd\u30d5\u30a1","object":"\u7269\u4f53","obstacle":"\u969c\u5bb3\u7269","unknown":"\u672a\u78ba\u5b9a"}
def label(item):
    kind=item.get("kind","unknown")
    if kind=="advertisement":return None
    text=LABELS.get(kind,LABELS["unknown"])
    if kind=="navigation_sign" and item.get("ocr_label"):text="OCR "+str(item["ocr_label"])[:24]
    elif item.get("source")=="teacher_registry" and isinstance(item.get("inliers"),int):text+=f" \u7167\u5408 {item['inliers']}\u70b9"+(" \u6587\u5b57\u672a\u78ba\u5b9a" if kind=="navigation_sign" else "")
    elif item.get("confidence_calibrated") is True and isinstance(item.get("confidence"),(int,float)) and math.isfinite(item["confidence"]) and 0<=item["confidence"]<=1:text+=f" {item['confidence']*100:.0f}%"
    elif isinstance(item.get("detector_score"),(int,float)) and math.isfinite(item["detector_score"]) and 0<=item["detector_score"]<=1:text+=f" \u30b9\u30b3\u30a2 {item['detector_score']*100:.0f}%"
    else:text+=" \u5019\u88dc"
    if item.get("tracked"):text+=" \u8ffd\u5f93"
    return text,COLORS.get(kind,COLORS["unknown"])
def header(fps,ocr_enabled,semantic,atlas,ad_filter=True):
    fps=max(0,float(fps)) if isinstance(fps,(int,float)) and math.isfinite(fps) else 0
    return f"LIVE  {fps:.1f} FPS  |  OCR {('ON' if ocr_enabled else '\u5f85\u6a5f')}  |  \u5e83\u544a\u9664\u5916 {('ON' if ad_filter else 'OFF')}  |  MAP {atlas}"
def label_position(x,y,X,Y,w,h,text_width,text_height):
    # Filled label goes above box; when clipped, keep it inside viewport.
    lx=max(0,min(x,w-text_width-12));ly=y-text_height-8
    if ly<0:ly=max(0,min(y+3,h-text_height-8))
    return lx,ly
