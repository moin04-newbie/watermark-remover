export type Box = [number, number, number, number];
export type Point = [number, number];
export type Stroke = { radius: number; points: Point[] };
export type Span = {
  start: number; end: number; box: Box | null;
  confidence: "proposed" | "review" | "missing" | "manual" | "skip";
  strokes: Stroke[];
};
