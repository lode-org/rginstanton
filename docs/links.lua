-- Org file links point to examples in the source tree alongside the manual.
function Link(link)
  local source = link.target:match("^%.%./%.%./(examples/.+)$")
  if source then
    link.target = "https://github.com/lode-org/rginstanton/blob/" ..
      os.getenv("RGINSTANTON_DOC_REF") .. "/" .. source
  end
  return link
end
