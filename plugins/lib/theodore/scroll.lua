--!strict
-- Relative scrolling on top of theodore.fn.winsaveview / winrestview.
-- Positive {delta} scrolls down, negative up. Returns (true, nil) or (nil, err).
local function scroll(delta: number): (boolean?, string?)
  local view, err = theodore.fn.winsaveview()
  if not view then
    return nil, err
  end
  return theodore.fn.winrestview({ topline = view.topline + delta })
end

return scroll
