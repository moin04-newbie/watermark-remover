"use client";

import { Layer, Line, Rect, Stage } from "react-konva";
import type { KonvaEventObject } from "konva/lib/Node";
import { useRef, useState } from "react";
import type { Box, Point, Span, Stroke } from "./editor-types";

type Props = {
  width: number; height: number; sourceWidth: number; sourceHeight: number;
  span?: Span; tool: "view" | "box" | "brush"; radius: number; padding: number;
  onBox: (box: Box) => void; onStroke: (stroke: Stroke) => void;
};

export default function Overlay({ width, height, sourceWidth, sourceHeight, span, tool, radius, padding, onBox, onStroke }: Props) {
  const gesture = useRef<Point[]>([]);
  const [draft, setDraft] = useState<Point[]>([]);
  const scaleX = width / sourceWidth;
  const scaleY = height / sourceHeight;
  const box = span?.box;
  const padded = box && !span.strokes.length && padding > 0
    ? rect([Math.max(0, box[0] - padding), Math.max(0, box[1] - padding)],
           [Math.min(sourceWidth, box[0] + box[2] + padding) - 1, Math.min(sourceHeight, box[1] + box[3] + padding) - 1])
    : null;
  const color = span?.confidence === "review" ? "#ffce77" : "#69e9b3";

  function point(event: KonvaEventObject<PointerEvent>): Point | null {
    const p = event.target.getStage()?.getPointerPosition();
    if (!p) return null;
    return [Math.max(0, Math.min(sourceWidth - 1, Math.round(p.x / scaleX))),
      Math.max(0, Math.min(sourceHeight - 1, Math.round(p.y / scaleY)))];
  }

  function rect(a: Point, b: Point): Box {
    return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.abs(a[0] - b[0]) + 1, Math.abs(a[1] - b[1]) + 1];
  }

  function finish(event: KonvaEventObject<PointerEvent>) {
    const end = point(event);
    const points = gesture.current;
    gesture.current = [];
    setDraft([]);
    if (!points.length || !end) return;
    if (tool === "box") {
      const region = rect(points[0], end);
      if (region[2] >= 4 && region[3] >= 4) onBox(region);
    } else if (tool === "brush" && box) {
      const local = [...points, end].map(([x, y]): Point => [
        Math.max(0, Math.min(box[2] - 1, x - box[0])), Math.max(0, Math.min(box[3] - 1, y - box[1])),
      ]);
      onStroke({ radius, points: local });
    }
  }

  const draftBox = tool === "box" && draft.length ? rect(draft[0], draft[draft.length - 1]) : null;
  return <div className="overlay" style={{
    pointerEvents: tool === "view" ? "none" : "auto",
    cursor: tool === "view" ? "default" : "crosshair",
  }}>
    <Stage width={width} height={height} onPointerDown={(e) => {
      const p = point(e);
      if (p && (tool === "box" || (tool === "brush" && box && p[0] >= box[0] && p[0] < box[0] + box[2] && p[1] >= box[1] && p[1] < box[1] + box[3]))) {
        gesture.current = [p];
        setDraft([p]);
      }
    }} onPointerMove={(e) => {
      if (!gesture.current.length) return;
      const p = point(e);
      if (p && gesture.current.length < 1999) {
        gesture.current = [...gesture.current, p];
        setDraft(gesture.current);
      }
    }} onPointerUp={finish} onPointerLeave={finish}>
      <Layer listening={false} scaleX={scaleX} scaleY={scaleY}>
        {padded && <Rect x={padded[0]} y={padded[1]} width={padded[2]} height={padded[3]}
          stroke={color} opacity={0.65} strokeWidth={1} strokeScaleEnabled={false} fill="#69e9b31a" />}
        {box && <Rect x={box[0]} y={box[1]} width={box[2]} height={box[3]}
          stroke={color} strokeWidth={2} strokeScaleEnabled={false} dash={[6, 4]} fill={span.strokes.length ? undefined : "#69e9b329"} />}
        {box && <LayerStrokes strokes={span.strokes} box={box} />}
        {draftBox && <Rect x={draftBox[0]} y={draftBox[1]} width={draftBox[2]}
          height={draftBox[3]} stroke="#f3f8f6" strokeWidth={2} strokeScaleEnabled={false} fill="#69e9b329" />}
        {tool === "brush" && draft.length > 0 && <Line points={draft.flat()}
          stroke="#69e9b3" opacity={0.55} strokeWidth={radius * 2} lineCap="round" lineJoin="round" />}
      </Layer>
    </Stage>
  </div>;
}

function LayerStrokes({ strokes, box }: { strokes: Stroke[]; box: Box }) {
  return <>{strokes.map((stroke, index) => <Line key={index} stroke="#69e9b3" opacity={0.55}
    points={stroke.points.flatMap(([x, y]) => [x + box[0], y + box[1]])}
    strokeWidth={stroke.radius * 2} lineCap="round" lineJoin="round" />)}</>;
}
