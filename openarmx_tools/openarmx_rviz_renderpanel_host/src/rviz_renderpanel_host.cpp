#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

#include <QApplication>
#include <QFile>
#include <QMainWindow>
#include <QSizePolicy>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

#include <rclcpp/rclcpp.hpp>

#include <rviz_common/display.hpp>
#include <rviz_common/panel_dock_widget.hpp>
#include <rviz_common/properties/property.hpp>
#include <rviz_common/render_panel.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction.hpp>
#include <rviz_common/tool.hpp>
#include <rviz_common/tool_manager.hpp>
#include <rviz_common/view_manager.hpp>
#include <rviz_common/view_controller.hpp>
#include <rviz_common/visualization_manager.hpp>
#include <rviz_common/window_manager_interface.hpp>
#include <rviz_rendering/render_window.hpp>

class RenderPanelHost final
  : public QMainWindow,
    public rviz_common::WindowManagerInterface
{
public:
  explicit RenderPanelHost()
  {
    setWindowFlags(Qt::Window | Qt::FramelessWindowHint);
    setWindowTitle("OpenArmX RViz RenderPanel");
    const char * width_value = std::getenv("OPENARMX_RVIZ_WIDTH");
    const char * height_value = std::getenv("OPENARMX_RVIZ_HEIGHT");
    const int initial_width =
      width_value != nullptr ? std::max(1, std::atoi(width_value)) : 1200;
    const int initial_height =
      height_value != nullptr ? std::max(1, std::atoi(height_value)) : 800;
    resize(initial_width, initial_height);
    setMinimumSize(1, 1);

    auto * central = new QWidget(this);
    central->setAttribute(Qt::WA_StyledBackground, true);
    central->setStyleSheet(
      "QWidget { background-color:#050A10; border:0px; padding:0px; }");
    auto * layout = new QVBoxLayout(central);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    render_panel_ = new rviz_common::RenderPanel(central);
    render_panel_->setAttribute(Qt::WA_StyledBackground, true);
    render_panel_->setStyleSheet(
      "QWidget { background-color:#050A10; border:0px; padding:0px; }");
    render_panel_->setMinimumSize(1, 1);
    render_panel_->setSizePolicy(
      QSizePolicy::Expanding, QSizePolicy::Expanding);
    central->setMinimumSize(1, 1);
    layout->addWidget(render_panel_);
    setCentralWidget(central);
  }

  void initializeRviz()
  {
    if (manager_ != nullptr) {
      return;
    }

    QApplication::processEvents();

    RCLCPP_INFO(
      rclcpp::get_logger("openarmx_rviz_renderpanel"),
      "Initializing RenderPanel after the host window is visible: %dx%d",
      render_panel_->width(), render_panel_->height());

    render_panel_->getRenderWindow()->initialize();

    ros_node_ =
      std::make_shared<rviz_common::ros_integration::RosNodeAbstraction>(
      "openarmx_rviz_renderpanel");

    const auto node = ros_node_->get_raw_node();
    manager_ = new rviz_common::VisualizationManager(
      render_panel_, ros_node_, this, node->get_clock());

    render_panel_->initialize(manager_);
    manager_->initialize();

    manager_->setFixedFrame("world");

    addDisplay("rviz_default_plugins/Grid", "Grid");
    addDisplay("rviz_default_plugins/RobotModel", "Robot Model");
    addMarkerArrayDisplay("Paint Path and Product", "/paint_visualization");
    addMarkerArrayDisplay("Actual TCP Path", "/actual_tcp_path");

    auto * move_camera =
      manager_->getToolManager()->addTool("rviz_default_plugins/MoveCamera");
    manager_->getToolManager()->setDefaultTool(move_camera);
    manager_->getToolManager()->setCurrentTool(move_camera);

    if (auto * view = manager_->getViewManager()->getCurrent()) {
      auto * distance = view->subProp("Distance");
      if (distance != nullptr) {
        distance->setValue(2.5);
      }
      auto * target_frame = view->subProp("Target Frame");
      if (target_frame != nullptr) {
        target_frame->setValue("world");
      }
    }

    manager_->startUpdate();

    RCLCPP_INFO(
      node->get_logger(),
      "RViz initialized. Fixed frame: %s. RenderPanel visible: %s. Size: %dx%d",
      manager_->getFixedFrame().toStdString().c_str(),
      render_panel_->isVisible() ? "true" : "false",
      render_panel_->width(), render_panel_->height());
  }

  ~RenderPanelHost() override
  {
    if (manager_ != nullptr) {
      manager_->stopUpdate();
      delete manager_;
      manager_ = nullptr;
    }
    render_panel_ = nullptr;
  }

  QWidget * getParentWindow() override
  {
    return this;
  }

  rviz_common::PanelDockWidget * addPane(
    const QString &, QWidget *, Qt::DockWidgetArea, bool) override
  {
    return nullptr;
  }

  void setStatus(const QString &) override
  {
  }

private:
  void addDisplay(const QString & class_id, const QString & display_name)
  {
    auto * display = manager_->createDisplay(class_id, display_name, true);
    if (display == nullptr) {
      throw std::runtime_error(
              "RViz could not load display plugin: " + class_id.toStdString());
    }

    RCLCPP_INFO(
      rclcpp::get_logger("openarmx_rviz_renderpanel"),
      "Created enabled RViz display: %s",
      display_name.toStdString().c_str());

    if (display_name == "Robot Model") {
      auto * description_source = display->subProp("Description Source");
      if (description_source != nullptr) {
        description_source->setValue("Topic");
      }

      auto * description_topic = display->subProp("Description Topic");
      if (description_topic != nullptr) {
        description_topic->setValue("/robot_description");
      }
    }
  }

  void addMarkerArrayDisplay(
    const QString & display_name, const QString & topic_name)
  {
    auto * display = manager_->createDisplay(
      "rviz_default_plugins/MarkerArray", display_name, true);
    if (display == nullptr) {
      throw std::runtime_error(
        "RViz could not load MarkerArray display: " + display_name.toStdString());
    }

    auto * topic = display->subProp("Topic");
    if (topic != nullptr) {
      topic->setValue(topic_name);
    }

    RCLCPP_INFO(
      rclcpp::get_logger("openarmx_rviz_renderpanel"),
      "Created enabled MarkerArray display: %s on %s",
      display_name.toStdString().c_str(),
      topic_name.toStdString().c_str());
  }

  rviz_common::RenderPanel * render_panel_{nullptr};
  rviz_common::VisualizationManager * manager_{nullptr};
  std::shared_ptr<rviz_common::ros_integration::RosNodeAbstraction> ros_node_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  QApplication app(argc, argv);

  try {
    RenderPanelHost window;
    window.setAttribute(Qt::WA_NativeWindow, true);
    const auto window_id = window.winId();

    const char * window_id_file =
      std::getenv("OPENARMX_RVIZ_WINDOW_ID_FILE");
    const char * embed_ready_file =
      std::getenv("OPENARMX_RVIZ_EMBED_READY_FILE");
    if (window_id_file == nullptr || window_id_file[0] == '\0' ||
      embed_ready_file == nullptr || embed_ready_file[0] == '\0')
    {
      throw std::runtime_error("RViz embedding handshake paths are not configured.");
    }

    {
      std::ofstream output(window_id_file, std::ios::trunc);
      if (!output.is_open()) {
        throw std::runtime_error("Could not publish the RViz native window ID.");
      }
      output << static_cast<unsigned long>(window_id) << std::endl;
    }

    QTimer attach_timer;
    QObject::connect(&attach_timer, &QTimer::timeout, [&]() {
      if (!QFile::exists(QString::fromLocal8Bit(embed_ready_file))) {
        return;
      }

      attach_timer.stop();
      QFile::remove(QString::fromLocal8Bit(embed_ready_file));
      window.show();
      QApplication::processEvents();
      try {
        window.initializeRviz();
      } catch (const std::exception & exception) {
        RCLCPP_ERROR(
          rclcpp::get_logger("openarmx_rviz_renderpanel"),
          "RViz initialization failed after embedding: %s", exception.what());
        app.exit(1);
      }
    });
    attach_timer.start(25);

    const int result = app.exec();
    rclcpp::shutdown();
    return result;
  } catch (const std::exception & exception) {
    RCLCPP_ERROR(rclcpp::get_logger("openarmx_rviz_renderpanel"), "%s", exception.what());
    rclcpp::shutdown();
    return 1;
  }
}
