# Test suite

These tests define the initial geometry and simulation contracts before the
implementation is written.

## Run

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Expected implementation modules

- `src/geometry.py`: `equilateral_triangle`, `point_in_triangle`
- `src/intersection.py`: `segment_intersection`
- `src/theta.py`: `rotate_point`, `normalize_angle`
- `src/escape.py`: `first_exit_distance`
- `src/optimizer.py`: `worst_case_distance`

The optimizer tests only check finite-sample worst-case aggregation. Passing
them does not establish a continuous worst-case bound or a mathematical
optimality proof.
