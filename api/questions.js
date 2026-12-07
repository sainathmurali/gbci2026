// The conference demo messenger has moved to the public paper issue tracker.
module.exports = async (_req, res) => {
  res.setHeader("Cache-Control", "no-store");
  return res.status(410).json({
    success: false,
    message: "Please use the paper repository for questions.",
    url: "https://github.com/sainathmurali/gbci2026/issues"
  });
};
