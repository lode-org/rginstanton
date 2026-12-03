-- Org file links point to examples in the source tree alongside the manual.
function Link(link)
  local document = link.target:match("^([%w_-]+)%.org$")
  if document then
    local label = pandoc.utils.stringify(link.content)
    return pandoc.RawInline("rst", ":doc:`" .. label .. " <" .. document .. ">`")
  end
  local source = link.target:match("^%.%./%.%./(.+)$")
  if source then
    link.target = "https://github.com/lode-org/rginstanton/blob/" ..
      os.getenv("RGINSTANTON_DOC_REF") .. "/" .. source
  end
  return link
end
