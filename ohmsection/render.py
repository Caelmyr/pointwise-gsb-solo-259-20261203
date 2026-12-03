"""Unit-preserving image exports with masked pixels and searchable sheet coordinates."""

from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
import csv

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from .native import npy_bytes, stable_json
from .units import InputError, real


PALETTES={
    'sigma':[[13,30,40],[17,57,69],[34,96,91],[80,163,130],[184,218,144],[246,228,151]],
    'beta':[[29,28,55],[46,45,115],[87,83,153],[142,116,178],[218,188,203],[249,229,195]],
    'change':[[36,65,145],[72,121,163],[181,213,216],[238,241,232],[243,184,120],[214,105,55],[148,46,54]],
    'raw':[[15,33,42],[38,65,85],[79,115,142],[137,165,178],[216,221,215],[255,250,231]],
}
QUANTITIES={
    'conductance_s':('Sheet conductance','S per square','sigma'),
    'susceptance_s':('Sheet susceptance','S per square','beta'),
    'susceptance_at_1khz_s':('Susceptance at 1 kHz','S per square','beta'),
    'conductance_change_s':('Conductance change','S per square','change'),
    'susceptance_change_s':('Susceptance change','S per square','change'),
    'source_reach_relative':('Relative electrical reach','relative','sigma'),
    'actual_reach_relative':('Relative matched source reach','relative','sigma'),
    'real_change_s':('Independent return change','S per square','change'),
    'imaginary_change_s':('Independent return susceptance change','S per square','change'),
    'primary_s':('First reconstructed visit','S per square','sigma'),
    'return_s':('Return reconstructed visit','S per square','sigma'),
    'image':('Physical image','physical units','raw'),
}


@dataclass(frozen=True)
class AxisImage:
    x: np.ndarray
    y: np.ndarray
    image: np.ndarray
    support: np.ndarray
    quantity: str
    title: str
    unit: str
    palette: str

    @classmethod
    def read(cls,source,component,override=None):
        if component not in QUANTITIES or component not in source:
            raise InputError('The selected result has no physical image for that quantity.')
        data=np.asarray(source[component],float)
        support=np.asarray(source.get('support'),bool)
        x=np.asarray(source.get('x_mm'),float)
        y=np.asarray(source.get('y_mm'),float)
        if data.ndim!=2 or data.shape!=support.shape or x.ndim!=1 or y.ndim!=1 or data.shape!=(len(y),len(x)):
            raise InputError('Only result images with actual spatial coordinates support physical export.')
        if not np.all(np.isfinite(data[support])) or not support.any() or len(x)<2 or len(y)<2:
            raise InputError('The selected physical export has missing or nonfinite survey support.')
        if x[0]>x[-1]:
            x,support,data=x[::-1],support[:,::-1],data[:,::-1]
        if y[0]>y[-1]:
            y,support,data=y[::-1],support[::-1],data[::-1]
        if not np.all(np.diff(x)>0) or not np.all(np.diff(y)>0):
            raise InputError('Physical export rows need monotonic surveyed coordinates.')
        title,unit,palette=QUANTITIES[component] if override is None else override
        return cls(x,y,data,support,component,title,unit,palette)

    @property
    def extent(self):
        dx,dy=[float(np.median(np.diff(axis)))/2 for axis in (self.x,self.y)]
        return [float(self.x[0]-dx),float(self.x[-1]+dx),float(self.y[0]-dy),float(self.y[-1]+dy)]

    def range(self,chosen=None):
        if chosen is not None:
            if not isinstance(chosen,list) or len(chosen)!=2:
                raise InputError('Set a physical color span with two finite values.')
            low,high=[real(v,'Image color limit',-1e9,1e9) for v in chosen]
            if high<=low:
                raise InputError('Image color span must have a strictly increasing physical range.')
            return low,high
        low,high=np.percentile(self.image[self.support],[1.,99.])
        margin=max(abs(float(low))*1e-5,1e-5)
        if self.palette=='change':
            high=max(abs(float(low)),abs(float(high)),margin)
            low=-high
        elif high-low<=margin:
            mid=(low+high)/2
            low,high=mid-margin,mid+margin
        return float(low),float(high)

    def rgba(self,limits=None):
        low,high=self.range(limits)
        data=np.select([self.support],[self.image],default=low)
        normalized=np.clip((data-low)/(high-low),0.,1.)
        lookup=np.asarray(PALETTES[self.palette],float)
        colors=np.stack([np.interp(normalized,np.linspace(0,1,len(lookup)),lookup[:,c]) for c in range(3)],axis=-1)
        alpha=self.support.astype(np.uint8)*255
        return np.concatenate((np.rint(colors).astype(np.uint8),alpha[...,None]),axis=-1)[::-1]

    def metadata(self,span):
        return {'physical_quantity':self.quantity,'title':self.title,'units':self.unit,
                'axes':['survey x in mm','survey y in mm'],'image_first_row':'maximum y in annotated PNG, minimum y in raw arrays',
                'pixel_center_x_mm':self.x.tolist(),'pixel_center_y_mm':self.y.tolist(),
                'display_limits':[float(x) for x in span],'survey_extent_mm':self.extent,
                'unmeasured_support':'separate byte mask, not a zero-valued measured pixel',
                'palette':self.palette,'measured_pixel_count':int(self.support.sum())}


def _axis_label(number):
    size=abs(number)
    return f'{number:.3g}' if size>1e3 or (0<size<.01) else f'{number:.2f}'.rstrip('0').rstrip('.')


def _text_font(size,bold=False):
    path='/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf'
    if Path(path).is_file():
        return ImageFont.truetype(path,size)
    return ImageFont.load_default(size=size)


def annotated_png(view,limits=None,citation=None):
    span=view.range(limits)
    canvas=Image.new('RGB',(840,724),(242,245,243))
    ink=ImageDraw.Draw(canvas)
    body=_text_font(15)
    label=_text_font(12)
    heading=_text_font(23,True)
    ink.text((52,31),view.title,fill=(21,38,40),font=heading)
    ink.text((53,67),view.unit,fill=(55,79,82),font=body)
    if citation:
        ink.text((53,693),str(citation)[:92],fill=(55,79,82),font=label)
    left,right,bottom,top=view.extent
    scale=min(593/(right-left),529/(top-bottom))
    width=max(1,int(round((right-left)*scale)))
    height=max(1,int(round((top-bottom)*scale)))
    x0=100+(593-width)//2
    y0=110+(529-height)//2
    ink.rectangle((x0,y0,x0+width,y0+height),fill=(218,226,222))
    raw=Image.fromarray(view.rgba(list(span)),mode='RGBA').resize((width,height),resample=Image.Resampling.NEAREST)
    canvas.paste(raw,(x0,y0),raw)
    ink.rectangle((x0,y0,x0+width,y0+height),outline=(102,132,132),width=1)
    for dist in np.linspace(0,1,5):
        xp=x0+int(round(width*dist))
        yp=y0+height-int(round(height*dist))
        ink.line((xp,y0+height,xp,y0+height+6),fill=(52,74,72),width=1)
        ink.text((xp,y0+height+16),_axis_label(left+(right-left)*dist),fill=(52,74,72),font=label,anchor='mm')
        ink.line((x0-7,yp,x0,yp),fill=(52,74,72),width=1)
        ink.text((x0-11,yp),_axis_label(bottom+(top-bottom)*dist),fill=(52,74,72),font=label,anchor='rm')
    ink.text((x0+width/2,y0+height+42),'x (mm)',fill=(28,49,51),font=body,anchor='mm')
    ink.text((29,y0+height/2),'y (mm)',fill=(28,49,51),font=body,anchor='lm')
    lookup=np.asarray(PALETTES[view.palette],float)
    samples=np.linspace(1.,0.,height)
    grad=np.stack([np.interp(samples,np.linspace(0,1,len(lookup)),lookup[:,i]) for i in range(3)],axis=-1)
    ribbon=Image.fromarray(np.rint(np.broadcast_to(grad[:,None,:],(height,18,3))).astype(np.uint8))
    canvas.paste(ribbon,(x0+width+35,y0))
    for term in (0.,.25,.5,.75,1.):
        yp=y0+int(round((1-term)*height))
        value=span[0]+(span[1]-span[0])*term
        ink.text((x0+width+61,yp),_axis_label(value),fill=(28,49,51),font=label,anchor='lm')
    recipe=PngImagePlugin.PngInfo()
    recipe.add_text('ohmsection_image_record',stable_json(view.metadata(span)).decode())
    file=BytesIO()
    canvas.save(file,format='PNG',pnginfo=recipe)
    return file.getvalue()


def table_bytes(view):
    data=StringIO(newline='')
    table=csv.writer(data,lineterminator='\n')
    table.writerow(['x_mm','y_mm',view.quantity,'supported'])
    for row,y in enumerate(view.y):
        for column,x in enumerate(view.x):
            keep=bool(view.support[row,column])
            value=float(view.image[row,column]) if keep else ''
            table.writerow([float(x),float(y),value,int(keep)])
    return data.getvalue().encode()


def report_image(report,component=None):
    if isinstance(report.get('raster'),dict):
        source=report['raster']
        if component is None:
            component=next((name for name in QUANTITIES if name in source),None)
        if component is None:
            raise InputError('The physical report has no scalar image member to export.')
        return AxisImage.read(source,component)
    exact={'potential_image':('Sheet electric potential','volts per 1 A normalization','change'),
           'density_image':('Sheet current density','A/mm per 1 A normalization','sigma'),
           'available_source_reach':('Actual source reach','relative','sigma'),
           'linear_resolution_kernel':('Spatial resolution kernel','relative','change'),
           'raw_pixels':('Survey camera witness','native camera ADC','raw'),
           'image_uncertainty':('Contact-driven conductance uncertainty','S per square','sigma'),
           'reactive_uncertainty':('Contact-driven susceptance uncertainty','S per square','beta')}
    key=component or next((name for name in exact if name in report),None)
    if key not in exact or key not in report:
        raise InputError('This report does not include a supported scalar measurement image.')
    return AxisImage.read(report[key],'image',exact[key])


def artifact_files(report,component=None,prefix='derived'):
    view=report_image(report,component)
    members={f'{prefix}/physical-map.png':annotated_png(view),
             f'{prefix}/physical-map.csv':table_bytes(view),
             f'{prefix}/spatial-metadata.json':stable_json(view.metadata(view.range())),
             f'{prefix}/support.npy':npy_bytes(view.support),
             f'{prefix}/values.npy':npy_bytes(view.image),
             f'{prefix}/survey-x-mm.npy':npy_bytes(view.x),
             f'{prefix}/survey-y-mm.npy':npy_bytes(view.y)}
    return members
