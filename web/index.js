import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "ComfyUIMaskManipulator.LoadVideoFolderSequential",
    nodeCreated(node) {
        if (node.comfyClass !== "LoadVideoFolderSequential") return;

        const indexWidget = node.widgets?.find((widget) => widget.name === "index");
        if (indexWidget) {
            indexWidget.options ??= {};
            indexWidget.options.control_after_generate = "increment";
        }

        const controlWidget = node.widgets?.find((widget) => widget.name === "control_after_generate");
        if (controlWidget) {
            controlWidget.value = "increment";
        }
    },
});
