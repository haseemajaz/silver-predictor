module.exports = {
  version: "1.0",
  title: "Silver Price Forecaster",
  description: "Silver futures (SI=F) dashboard with live Yahoo Finance prices, SMA and RSI indicators, linear-regression trend projections from 1 day to 1 year, and an ROI calculator by budget or weight. No API key needed; needs internet for market data. Not financial advice.",
  icon: "icon.png",
  menu: async (kernel) => {
    let installed = await kernel.exists(__dirname, "env")
    let installing = kernel.running(__dirname, "install.json")
    if (installing) {
      return [{ default: true, icon: "fa-solid fa-plug", text: "Installing", href: "install.json" }]
    } else if (installed) {
      let running = kernel.running(__dirname, "start.json")
      if (running) {
        let local = kernel.memory.local[__dirname]
        if (local && local.url) {
          return [
            { default: true, icon: "fa-solid fa-rocket", text: "Open Web UI", href: local.url },
            { icon: "fa-solid fa-terminal", text: "Terminal", href: "start.json" }
          ]
        } else {
          return [{ default: true, icon: "fa-solid fa-terminal", text: "Running", href: "start.json" }]
        }
      } else {
        return [
          { default: true, icon: "fa-solid fa-power-off", text: "Start", href: "start.json" },
          { icon: "fa-solid fa-arrow-rotate-right", text: "Update", href: "update.json" },
          { icon: "fa-solid fa-trash", text: "Reset", href: "reset.json" }
        ]
      }
    } else {
      return [{ default: true, icon: "fa-solid fa-plug", text: "Install", href: "install.json" }]
    }
  }
}
