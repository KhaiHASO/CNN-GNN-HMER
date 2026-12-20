"""Schema-valid OOXML slide transitions and fade entrance animations for PowerPoint."""

from __future__ import annotations

from typing import List, Sequence

from lxml import etree

P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
NSMAP = {"p": P_NS}


def _p(tag: str, attrib: dict[str, str] | None = None) -> etree._Element:
    return etree.Element(f"{{{P_NS}}}{tag}", attrib or {})


def group_ids(*shapes) -> List[int]:
    """Return non-null shape IDs as a single click-animation group."""
    return [int(sh.shape_id) for sh in shapes if sh is not None]


def add_slide_transition(slide, kind: str = "fade", speed: str = "med") -> None:
    """Insert or replace <p:transition> on a slide in ECMA-376 CT_Slide order.

    CT_Slide child order: cSld, clrMapOvr, transition, timing, extLst.
    Supported kinds: "fade" (content slides), "push" (section dividers, dir="l").
    """
    if speed not in {"slow", "med", "fast"}:
        raise ValueError(f"Unsupported transition speed: {speed}")

    sld = slide._element

    # Remove existing transition if present
    for old in list(sld.findall(f"{{{P_NS}}}transition")):
        sld.remove(old)

    tr = _p("transition", {"spd": speed})
    if kind == "fade":
        tr.append(_p("fade"))
    elif kind == "push":
        tr.append(_p("push", {"dir": "l"}))
    else:
        raise ValueError(f"Unsupported transition kind: {kind}")

    # Insert immediately after clrMapOvr (or cSld if absent), before timing/extLst
    clr = sld.find(f"{{{P_NS}}}clrMapOvr")
    if clr is not None:
        idx = list(sld).index(clr) + 1
    else:
        csld = sld.find(f"{{{P_NS}}}cSld")
        idx = (list(sld).index(csld) + 1) if csld is not None else len(sld)
    sld.insert(idx, tr)


def add_fade_entrance_animations(
    slide,
    shape_groups: Sequence[Sequence[int]],
    duration_ms: int = 350,
) -> None:
    """Attach clean click-by-click fade entrance animations via <p:timing>.

    Each inner sequence in `shape_groups` represents one mouse click:
      - First shape in the group uses nodeType="clickEffect"
      - Remaining shapes in the group use nodeType="withEffect" so the whole
        card/group fades in smoothly together.
    """
    cleaned_groups = [[int(spid) for spid in grp] for grp in shape_groups if grp]
    if not cleaned_groups:
        return

    valid_ids = {int(sh.shape_id) for sh in slide.shapes}
    for grp in cleaned_groups:
        for spid in grp:
            if spid not in valid_ids:
                raise ValueError(f"Animation references missing spid={spid} on slide")

    sld = slide._element
    for old in list(sld.findall(f"{{{P_NS}}}timing")):
        sld.remove(old)

    next_id = 1

    def alloc_id() -> str:
        nonlocal next_id
        val = str(next_id)
        next_id += 1
        return val

    timing = _p("timing")
    tn_lst = _p("tnLst")
    timing.append(tn_lst)

    # Root timeline node (id=1)
    root_par = _p("par")
    root_ctn = _p("cTn", {"id": alloc_id(), "dur": "indefinite", "restart": "never", "nodeType": "tmRoot"})
    root_children = _p("childTnLst")
    root_ctn.append(root_children)
    root_par.append(root_ctn)
    tn_lst.append(root_par)

    # Main sequence (id=2)
    seq = _p("seq", {"concurrent": "1", "nextAc": "seek"})
    seq_ctn = _p("cTn", {"id": alloc_id(), "dur": "indefinite", "nodeType": "mainSeq"})
    seq_children = _p("childTnLst")
    seq_ctn.append(seq_children)
    seq.append(seq_ctn)

    # Standard PowerPoint prev/next trigger conditions
    prev_lst = _p("prevCondLst")
    prev_cond = _p("cond", {"evt": "onPrev", "delay": "0"})
    prev_tgt = _p("tgtEl")
    prev_tgt.append(_p("sldTgt"))
    prev_cond.append(prev_tgt)
    prev_lst.append(prev_cond)
    seq.append(prev_lst)

    next_lst = _p("nextCondLst")
    next_cond = _p("cond", {"evt": "onNext", "delay": "0"})
    next_tgt = _p("tgtEl")
    next_tgt.append(_p("sldTgt"))
    next_cond.append(next_tgt)
    next_lst.append(next_cond)
    seq.append(next_lst)

    root_children.append(seq)

    bld_lst = _p("bldLst")
    seen_bld: set[int] = set()
    dur_str = str(int(duration_ms))

    for grp in cleaned_groups:
        # Outer click wrapper (waits for click: delay="indefinite")
        click_par = _p("par")
        click_ctn = _p("cTn", {"id": alloc_id(), "fill": "hold"})
        click_st = _p("stCondLst")
        click_st.append(_p("cond", {"delay": "indefinite"}))
        click_ctn.append(click_st)
        click_children = _p("childTnLst")
        click_ctn.append(click_children)
        click_par.append(click_ctn)
        seq_children.append(click_par)

        # Inner simultaneous wrapper (delay="0")
        inner_par = _p("par")
        inner_ctn = _p("cTn", {"id": alloc_id(), "fill": "hold"})
        inner_st = _p("stCondLst")
        inner_st.append(_p("cond", {"delay": "0"}))
        inner_ctn.append(inner_st)
        inner_children = _p("childTnLst")
        inner_ctn.append(inner_children)
        inner_par.append(inner_ctn)
        click_children.append(inner_par)

        for j, spid in enumerate(grp):
            spid_str = str(spid)
            node_type = "clickEffect" if j == 0 else "withEffect"

            eff_par = _p("par")
            eff_ctn = _p(
                "cTn",
                {
                    "id": alloc_id(),
                    "presetID": "10",
                    "presetClass": "entr",
                    "presetSubtype": "0",
                    "fill": "hold",
                    "grpId": "0",
                    "nodeType": node_type,
                },
            )
            eff_st = _p("stCondLst")
            eff_st.append(_p("cond", {"delay": "0"}))
            eff_ctn.append(eff_st)
            eff_children = _p("childTnLst")

            # <p:set> visibility -> visible
            set_el = _p("set")
            set_cbh = _p("cBhvr")
            set_ctn = _p("cTn", {"id": alloc_id(), "dur": "1", "fill": "hold"})
            set_st = _p("stCondLst")
            set_st.append(_p("cond", {"delay": "0"}))
            set_ctn.append(set_st)
            set_cbh.append(set_ctn)
            set_tgt = _p("tgtEl")
            set_tgt.append(_p("spTgt", {"spid": spid_str}))
            set_cbh.append(set_tgt)
            attr_lst = _p("attrNameLst")
            attr_name = _p("attrName")
            attr_name.text = "style.visibility"
            attr_lst.append(attr_name)
            set_cbh.append(attr_lst)
            set_el.append(set_cbh)
            to_el = _p("to")
            to_el.append(_p("strVal", {"val": "visible"}))
            set_el.append(to_el)
            eff_children.append(set_el)

            # <p:animEffect> smooth fade in
            anim = _p("animEffect", {"transition": "in", "filter": "fade"})
            anim_cbh = _p("cBhvr")
            anim_ctn = _p("cTn", {"id": alloc_id(), "dur": dur_str})
            anim_cbh.append(anim_ctn)
            anim_tgt = _p("tgtEl")
            anim_tgt.append(_p("spTgt", {"spid": spid_str}))
            anim_cbh.append(anim_tgt)
            anim.append(anim_cbh)
            eff_children.append(anim)

            eff_ctn.append(eff_children)
            eff_par.append(eff_ctn)
            inner_children.append(eff_par)

            if spid not in seen_bld:
                bld_lst.append(_p("bldP", {"spid": spid_str, "grpId": "0"}))
                seen_bld.add(spid)

    timing.append(bld_lst)

    # Insert right after transition (or clrMapOvr/cSld), before extLst
    ext = sld.find(f"{{{P_NS}}}extLst")
    if ext is not None:
        idx = list(sld).index(ext)
    else:
        idx = len(sld)
    sld.insert(idx, timing)
