"""Schema-valid OOXML slide transitions, fade entrance animations, and auto-play looping muted video."""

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

    for old in list(sld.findall(f"{{{P_NS}}}transition")):
        sld.remove(old)

    tr = _p("transition", {"spd": speed})
    if kind == "fade":
        tr.append(_p("fade"))
    elif kind == "push":
        tr.append(_p("push", {"dir": "l"}))
    else:
        raise ValueError(f"Unsupported transition kind: {kind}")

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
    autoplay_video_spids: Sequence[int] = (),
) -> None:
    """Attach click-by-click fade entrance animations and/or auto-play looping muted videos.

    - `autoplay_video_spids`: embedded videos triggered automatically on slide entry
      (`cmd="playFrom(0.0)"`, `nodeType="afterEffect"`/`"withEffect"`), looped continuously
      (`repeatCount="indefinite"`) and muted (`vol="0" mute="1"`).
    - `shape_groups`: each inner sequence fades in smoothly together on one mouse click.
    """
    cleaned_groups = [[int(spid) for spid in grp] for grp in shape_groups if grp]
    vid_ids = [int(spid) for spid in autoplay_video_spids]
    if not cleaned_groups and not vid_ids:
        return

    valid_ids = {int(sh.shape_id) for sh in slide.shapes}
    for grp in cleaned_groups:
        for spid in grp:
            if spid not in valid_ids:
                raise ValueError(f"Animation references missing spid={spid} on slide")
    for spid in vid_ids:
        if spid not in valid_ids:
            raise ValueError(f"Autoplay video references missing spid={spid} on slide")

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

    # 1) Auto-play trigger commands for embedded videos (start immediately with slide)
    if vid_ids:
        auto_par = _p("par")
        auto_ctn = _p("cTn", {"id": alloc_id(), "fill": "hold"})
        auto_st = _p("stCondLst")
        auto_st.append(_p("cond", {"delay": "0"}))
        auto_ctn.append(auto_st)
        auto_children = _p("childTnLst")
        auto_ctn.append(auto_children)
        auto_par.append(auto_ctn)

        inner_par = _p("par")
        inner_ctn = _p("cTn", {"id": alloc_id(), "fill": "hold"})
        inner_st = _p("stCondLst")
        inner_st.append(_p("cond", {"delay": "0"}))
        inner_ctn.append(inner_st)
        inner_children = _p("childTnLst")
        inner_ctn.append(inner_children)
        inner_par.append(inner_ctn)
        auto_children.append(inner_par)

        for j, vspid in enumerate(vid_ids):
            node_type = "afterEffect" if j == 0 else "withEffect"
            v_par = _p("par")
            v_ctn = _p(
                "cTn",
                {
                    "id": alloc_id(),
                    "presetID": "1",
                    "presetClass": "mediacall",
                    "presetSubtype": "0",
                    "fill": "hold",
                    "nodeType": node_type,
                },
            )
            v_st = _p("stCondLst")
            v_st.append(_p("cond", {"delay": "0"}))
            v_ctn.append(v_st)
            v_children = _p("childTnLst")

            cmd = _p("cmd", {"type": "call", "cmd": "playFrom(0.0)"})
            cbh = _p("cBhvr")
            cmd_ctn = _p("cTn", {"id": alloc_id(), "dur": "1", "fill": "hold"})
            cbh.append(cmd_ctn)
            tgt_el = _p("tgtEl")
            tgt_el.append(_p("spTgt", {"spid": str(vspid)}))
            cbh.append(tgt_el)
            cmd.append(cbh)
            v_children.append(cmd)

            v_ctn.append(v_children)
            v_par.append(v_ctn)
            inner_children.append(v_par)

        seq_children.append(auto_par)

    root_children.append(seq)

    # 2) Click-by-click fade entrance animations
    bld_lst = _p("bldLst")
    seen_bld: set[int] = set()
    dur_str = str(int(duration_ms))

    for grp in cleaned_groups:
        click_par = _p("par")
        click_ctn = _p("cTn", {"id": alloc_id(), "fill": "hold"})
        click_st = _p("stCondLst")
        click_st.append(_p("cond", {"delay": "indefinite"}))
        click_ctn.append(click_st)
        click_children = _p("childTnLst")
        click_ctn.append(click_children)
        click_par.append(click_ctn)
        seq_children.append(click_par)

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

    # 3) Sibling <p:video> media nodes under tmRoot/childTnLst (loop continuously + muted)
    for vspid in vid_ids:
        vid_el = _p("video")
        cmedia = _p("cMediaNode", {"vol": "0", "mute": "1", "showWhenStopped": "1"})
        vctn = _p("cTn", {"id": alloc_id(), "repeatCount": "indefinite", "fill": "hold", "display": "0"})
        vst = _p("stCondLst")
        vst.append(_p("cond", {"delay": "indefinite"}))
        vctn.append(vst)
        vend = _p("endCondLst")
        end_cond = _p("cond", {"evt": "onStopAudio", "delay": "0"})
        end_tgt = _p("tgtEl")
        end_tgt.append(_p("sldTgt"))
        end_cond.append(end_tgt)
        vend.append(end_cond)
        vctn.append(vend)
        cmedia.append(vctn)
        vtgt = _p("tgtEl")
        vtgt.append(_p("spTgt", {"spid": str(vspid)}))
        cmedia.append(vtgt)
        vid_el.append(cmedia)
        root_children.append(vid_el)

    if len(bld_lst) > 0:
        timing.append(bld_lst)

    ext = sld.find(f"{{{P_NS}}}extLst")
    if ext is not None:
        idx = list(sld).index(ext)
    else:
        idx = len(sld)
    sld.insert(idx, timing)


def add_autoplay_loop_videos(slide, video_spids: Sequence[int]) -> None:
    """Attach auto-play, seamless-loop, muted video playback without extra click animations."""
    add_fade_entrance_animations(slide, [], autoplay_video_spids=video_spids)
