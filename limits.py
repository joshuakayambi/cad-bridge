"""Shared check thresholds. Kept free of heavy imports so the MCP server starts fast."""

THIN_WARN = 1.2      # mm: below this, FDM prints get weak (fewer than 3 perimeters)
THIN_FAIL = 0.8      # mm: below this, most printers cannot print it reliably
