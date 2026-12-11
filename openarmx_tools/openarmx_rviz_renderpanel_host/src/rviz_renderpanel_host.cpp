#include <algorithm>
#include <cstdlib>
#include <csignal>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

#include <QApplication>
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

namespace
{
volatile std::sig_atomic_t shutdown_requested = 0;

void request_shutdown(int)
{
  shutdown_requested = 1;
}
}  // namespace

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

    const char * mode_value = std::getenv("OPENARMX_RVIZ_MODE");
    const bool three_robot_mode =
      mode_value != nullptr && std::string(mode_value) == "three_robot";

    addDisplay("rviz_default_plugins/Grid", "World Grid");
    if (three_robot_mode) {
      addRobotModelDisplay("OpenArmX Robot 1", "/robot1/robot_description");
      addRobotModelDisplay("OpenArmX Robot 2", "/robot2/robot_description");
      addRobotModelDisplay("OpenArmX Robot 3", "/robot3/robot_description");
      addWorldAxesDisplay();
      addMarkerArrayDisplay("Wall and Authoritative Product", "/cell_visualization");
      addMarkerArrayDisplay("Robot 1 CSV Waypoints and Planned TCP Path", "/robot1/paint_visualization");
      addMarkerArrayDisplay("Robot 2 CSV Waypoints and Planned TCP Path", "/robot2/paint_visualization");
      addMarkerArrayDisplay("Robot 3 CSV Waypoints and Planned TCP Path", "/robot3/paint_visualization");
      addMarkerArrayDisplay("Robot 1 Executed TCP Trail", "/robot1/actual_tcp_path");
      addMarkerArrayDisplay("Robot 2 Executed TCP Trail", "/robot2/actual_tcp_path");
      addMarkerArrayDisplay("Robot 3 Executed TCP Trail", "/robot3/actual_tcp_path");
    } else {
      addRobotModelDisplay("Robot Model", "/robot_description");
      addMarkerArrayDisplay("Actual TCP Path", "/actual_tcp_path");
      addMarkerArrayDisplay("CSV Product and Trajectory", "/paint_visualization");
    }

    auto * move_camera =
      manager_->getToolManager()->addTool("rviz_default_plugins/MoveCamera");
    manager_->getToolManager()->setDefaultTool(move_camera);
    manager_->getToolManager()->setCurrentTool(move_camera);

    if (auto * view = manager_->getViewManager()->getCurrent()) {
      auto * distance = view->subProp("Distance");
      if (distance != nullptr) {
        distance->setValue(three_robot_mode ? 6.5 : 2.5);
      }
      if (three_robot_mode) {
        auto * focal_point = view->subProp("Focal Point");
        if (focal_point != nullptr) {
          auto * focal_x = focal_point->subProp("X");
          auto * focal_y = focal_point->subProp("Y");
          auto * focal_z = focal_point->subProp("Z");
          if (focal_x != nullptr) focal_x->setValue(0.9);
          if (focal_y != nullptr) focal_y->setValue(0.0);
          if (focal_z != nullptr) focal_z->setValue(0.45);
        }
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

  }

  void addRobotModelDisplay(
    const QString & display_name, const QString & description_topic)
  {
    auto * display = manager_->createDisplay(
      "rviz_default_plugins/RobotModel", display_name, true);
    if (display == nullptr) {
      throw std::runtime_error(
        "RViz could not load RobotModel display: " + display_name.toStdString());
    }

    auto * description_source = display->subProp("Description Source");
    if (description_source != nullptr) {
      description_source->setValue("Topic");
    }
    auto * description = display->subProp("Description Topic");
    if (description != nullptr) {
      description->setValue(description_topic);
    }

    RCLCPP_INFO(
      rclcpp::get_logger("openarmx_rviz_renderpanel"),
      "Created enabled RobotModel display: %s from %s",
      display_name.toStdString().c_str(),
      description_topic.toStdString().c_str());
  }

  void addWorldAxesDisplay()
  {
    auto * display = manager_->createDisplay(
      "rviz_default_plugins/Axes", "World Coordinate Axes", true);
    if (display == nullptr) {
      throw std::runtime_error(
        "RViz could not load the world Axes display plugin.");
    }

    auto * reference_frame = display->subProp("Reference Frame");
    if (reference_frame != nullptr) {
      reference_frame->setValue("world");
    }
    auto * length = display->subProp("Length");
    if (length != nullptr) {
      length->setValue(0.35);
    }
    auto * radius = display->subProp("Radius");
    if (radius != nullptr) {
      radius->setValue(0.015);
    }

    RCLCPP_INFO(
      rclcpp::get_logger("openarmx_rviz_renderpanel"),
      "Created world-only coordinate axes in frame: world");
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

  struct sigaction shutdown_action {};
  shutdown_action.sa_handler = request_shutdown;
  sigemptyset(&shutdown_action.sa_mask);
  shutdown_action.sa_flags = 0;
  sigaction(SIGINT, &shutdown_action, nullptr);
  sigaction(SIGTERM, &shutdown_action, nullptr);

  QTimer shutdown_timer;
  QObject::connect(&shutdown_timer, &QTimer::timeout, &app, [&app]() {
    if (shutdown_requested != 0) {
      app.quit();
    }
  });
  shutdown_timer.start(100);

  try {
    RenderPanelHost window;
    window.show();
    QApplication::processEvents();

    const char * window_id_file =
      std::getenv("OPENARMX_RVIZ_WINDOW_ID_FILE");
    if (window_id_file != nullptr && window_id_file[0] != '\0') {
      std::ofstream output(window_id_file, std::ios::trunc);
      if (output.is_open()) {
        output << static_cast<unsigned long>(window.winId()) << std::endl;
      }
    }

    window.initializeRviz();

    const int result = app.exec();
    rclcpp::shutdown();
    return result;
  } catch (const std::exception & exception) {
    RCLCPP_ERROR(rclcpp::get_logger("openarmx_rviz_renderpanel"), "%s", exception.what());
    rclcpp::shutdown();
    return 1;
  }
}
