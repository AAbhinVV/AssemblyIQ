"""Build prediction-free CAD/photo component sheets for visual labeling."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from inspection import read_image,parse_mapping,part_masks

def main():
    out=Path('annotations');out.mkdir(exist_ok=True)
    inventory=[]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    for folder in [Path('data'),Path('data/TestCase2')]:
        cad=read_image(folder/'FG_00.png');mask=read_image(folder/'Mask_00_00.bmp')
        masks=part_masks(mask,parse_mapping(json.loads((folder/'0000.json').read_text())))
        for photo in sorted(folder.glob('BG_*.png')):
            real=read_image(photo)
            key=folder.name+'-'+photo.stem
            board=Image.new('RGB',(1440,8*230),(240,243,239));draw=ImageDraw.Draw(board)
            for i,(name,region) in enumerate(masks.items()):
                x0=(i%4)*360;y0=(i//4)*230
                ys,xs=np.where(region)
                area=len(xs)
                row=dict(input=str(photo),part=name,pixels=area)
                if area:
                    x,y,x2,y2=int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)
                    row.update(bbox=[x,y,x2,y2],centroid=[float(xs.mean()),float(ys.mean())])
                    pad=max(25,int(max(x2-x,y2-y)*.25));x=max(0,x-pad);y=max(0,y-pad);x2=min(cad.shape[1],x2+pad);y2=min(cad.shape[0],y2+pad)
                    for j,img in enumerate([cad,real]):
                        crop=img[y:y2,x:x2].copy()
                        contours,_=cv2.findContours(region[y:y2,x:x2],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(crop,contours,-1,(255,70,40),1)
                        tile=Image.fromarray(crop);tile.thumbnail((172,170));board.paste(tile,(x0+j*180,y0+45))
                label=name.split(' [')[0]
                draw.text((x0+4,y0+3),f'{i+1:02} {label[:32]}',font=font,fill='black')
                draw.text((x0+4,y0+23),f'{area} mask pixels | CAD / photo',font=font,fill='black')
                inventory.append(row)
            board.save(out/(key+'.jpg'))
    (out/'inventory.json').write_text(json.dumps(inventory,indent=2))

if __name__=='__main__':main()
