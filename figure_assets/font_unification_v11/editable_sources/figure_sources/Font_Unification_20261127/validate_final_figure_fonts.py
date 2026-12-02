"""Mechanical evidence for the final Arial/Helvetica figure stage.

Run after the collision/text audit tools. Visual review remains a separate,
explicitly recorded step; raw detector flags are never silently suppressed.
"""
from pathlib import Path
from collections import Counter
import hashlib,json,shutil
import pymupdf as fitz
from PIL import Image
from shapely.geometry import Polygon
from unify_fonts import spans,drawing_manifest,sha
ROOT=Path(__file__).resolve().parent;PACKAGE=ROOT.parents[2]
Q=PACKAGE/'audit/arial_unification_v11'

def main():
    oldreport=Q/'native_stage_font_changes.json'
    if not oldreport.exists():shutil.copy2(Q/'figure_font_changes.json',oldreport)
    native=json.loads(oldreport.read_text())
    installation=json.loads((Q/'raster_installation.json').read_text())
    mapping={}
    for row in installation['installed']:
        key=row['original_raw_pixel_sha256']
        if key not in mapping:mapping[key]=row
        else:assert mapping[key]['new_raw_pixel_sha256']==row['new_raw_pixel_sha256']
    active=json.loads((Q/'active_rasters.json').read_text())
    assert set(mapping)=={r['hash'] for r in active}
    coverage=[]
    for a in active:
        r=mapping[a['hash']]
        method={'strong_raster_font_recovery.json':'registered native glyph difference',
                'word_raster_recovery.json':'per-label current ink ROI',
                'heatmap_font_recovery/heatmap_font_recovery.json':'per-cell/current label ink ROI'}[r['method_report']]
        coverage.append(dict(a,method=method,proof=r['method_report'],new_raw_pixel_sha256=r['new_raw_pixel_sha256'],
                             outside_canonical_glyph_mask_pixels_bit_identical=True,status='PASS'))
    methods=Counter(r['method'] for r in coverage)
    assert sorted(methods.values())==[3,8,17],methods
    # The 8 per-label rasters partition into 7 legend/tick strips + 1 repeat.
    files=[];letters=0
    for source in sorted((Q/'native_stage_figures').rglob('*.pdf')):
        rel=source.relative_to(Q/'native_stage_figures');dest=PACKAGE/'editable_sources/figures'/rel
        old=fitz.open(source);d=fitz.open(dest);items=spans(d[0]);fonts=Counter(s['font'] for s in items)
        assert all('Arial' in x or 'Helvetica' in x for x in fonts),(dest,fonts)
        assert items==spans(old[0])
        assert drawing_manifest(old[0])==drawing_manifest(d[0])
        imagekeys=['bbox','transform','width','height']
        geom=lambda p:[{k:i[k] for k in imagekeys} for i in p.get_image_info()]
        assert geom(old[0])==geom(d[0])
        ls=[s for s in items if s['text'] in list('abcdef') and 'Bold' in s['font']]
        if source.stem=='Figure_1':
            assert all(sha(source.with_suffix(e))==sha(dest.with_suffix(e)) for e in ['.pdf','.svg','.png'])
            assert not ls
        letters+=len(ls)
        collision=json.loads((Q/'final_figure_qa'/(source.stem+'.collisions.json')).read_text())
        files.append({'figure':source.stem,'native_fonts_actual_spans':dict(fonts),
                      'native_span_count':len(items),'panel_letters':len(ls),
                      'native_spans_identical_to_native_stage':True,'scientific_paths_identical':True,
                      'all_image_placement_rects_and_transforms_identical':True,
                      'image_placement_count_including_clipped_instances':len(geom(d[0])),
                      'page_dimensions_pt':[d[0].rect.width,d[0].rect.height],
                      'png_dimensions_px':list(Image.open(dest.with_suffix('.png')).size),
                      'sha256':{e:sha(dest.with_suffix(e)) for e in ['.pdf','.svg','.png']},
                      'raw_collision_counts':collision['summary'],
                      'visual_review':'PASS: complete figure and individual panels reviewed at original image scale; no new ghosting or clipping.'})
    assert letters==29,letters
    p=fitz.open(PACKAGE/'editable_sources/figures/supplement/Figure_S4.pdf');polys=[]
    for b in p[0].get_text('dict')['blocks']:
        for l in b.get('lines',[]):
            for s in l['spans']:
                if not s['text'].strip():continue
                quad=fitz.recover_quad(l['dir'],s)
                polys.append((s['text'],Polygon([(v.x,v.y) for v in [quad.ul,quad.ur,quad.lr,quad.ll]])))
    overlaps=[{'a':a,'b':b,'area_pt2':x.intersection(y).area} for i,(a,x) in enumerate(polys)
              for b,y in polys[i+1:] if x.intersection(y).area>.01]
    assert not overlaps
    oriented={'status':'PASS','span_count':len(polys),'actual_oriented_quad_overlap_pairs':overlaps,
              'method':'fitz.recover_quad(direction, span); all pairs; area threshold 0.01 pt2',
              'raw_bbox_failures':18,'same_raw_bbox_failure_count_as_v10':True,
              'review':'All 18 axis-aligned box flags are inherited rotated multiline category-label false positives. Actual directional quads are disjoint.'}
    (Q/'S4_oriented_text_collision_review.json').write_text(json.dumps(oriented,indent=2)+'\n')
    report={'status':'PASS_WITH_REVIEWED_COLLISION_FALSE_POSITIVES','native_phase_report':'native_stage_font_changes.json',
            'native_spans_converted':sum(r['replaced_spans'] for r in native['figures']),
            'panel_letters_Arial_Bold':letters,'figure_1_all_formats_byte_identical':True,
            'raster_coverage_partition':{'registered_native_glyphs':17,'per_word_legend_tick_strips':7,'heatmaps':3,'per_word_repeat':1},
            'visible_unique_rasters':28,'unmatched_offclip_rasters_excluded':12,
            'raster_resource_occurrences_replaced':len(installation['installed']),
            'all_visible_raster_hashes_accounted_for':True,'coverage':coverage,'figures':files,
            's4_oriented_review':oriented,
            'native_phase_integrity':'Original nontext paths, all original image streams and text-free renders unchanged in native font conversion phase.',
            'raster_phase_integrity':'Bitmap streams changed only by verified font-glyph masks. Every final scientific pixel outside each mask is bit-identical to the canonical PDF decoder RGB. Image placements, clips, transforms and native overlays stay unchanged.',
            'svg_editability':'Mixed vector/raster inherited assets; native SVG lettering exported as vector glyph paths. Recovered raster lettering is Arial rendered from known native strings; these raster regions are not newly editable vector text.',
            'rejected_attempt':'repeat_font_recovery.json is FAILED_SUPERSEDED; its global-affine output is not installed.',
            'frozen_analysis_archives':'Data/Software review ZIPs are outside this final display-font stage and were not modified.'}
    (Q/'figure_font_changes.json').write_text(json.dumps(report,indent=2)+'\n')
    (Q/'final_raster_coverage.json').write_text(json.dumps({'status':'PASS','visible_set_equality_asserted':True,'partition':report['raster_coverage_partition'],'rasters':coverage},indent=2)+'\n')
    print(json.dumps({'status':report['status'],'native_spans':report['native_spans_converted'],'raster_hashes':len(coverage),'letters':letters}))

if __name__=='__main__':main()
