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
#include <geometry_msgs/msg/point.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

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
    setWindowTitle("OpenArmX RViz RenderPanel Test");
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
    addDisplay("rviz_default_plugins/RobotModel", "Robot 2 Model");
    addMarkerArrayDisplay("Actual TCP Path", "/actual_tcp_path");
    addMarkerArrayDisplay("CSV Product and Trajectory", "/paint_visualization");
    addMarkerArrayDisplay("Robot 2 Actual TCP Path", "/robot2/actual_tcp_path");
    addMarkerArrayDisplay("Robot 2 Product and CSV Trajectory", "/robot2/paint_visualization");
    startWorldAxesPublisher(node);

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

    if (display_name == "Robot Model" || display_name == "Robot 2 Model") {
      auto * description_source = display->subProp("Description Source");
      if (description_source != nullptr) {
        description_source->setValue("Topic");
      }

      auto * description_topic = display->subProp("Description Topic");
      if (description_topic != nullptr) {
        description_topic->setValue(
          display_name == "Robot 2 Model" ?
          "/robot2/robot_description" : "/robot_description");
      }
    }
  }

  void startWorldAxesPublisher(const rclcpp::Node::SharedPtr & node)
  {
    world_axes_publisher_ =
      node->create_publisher<visualization_msgs::msg::MarkerArray>(
      "/openarmx_embedded_world_axes", rclcpp::QoS(10));

    addMarkerArrayDisplay(
      "World Coordinate Axes", "/openarmx_embedded_world_axes");

    world_axes_timer_ = new QTimer(this);
    world_axes_timer_->setInterval(500);
    QObject::connect(
      world_axes_timer_, &QTimer::timeout, this,
      [this]() {
        if (!world_axes_publisher_) {
          return;
        }

        visualization_msgs::msg::MarkerArray array;
        const auto make_arrow = [](
          int id, const geometry_msgs::msg::Point & end,
          float red, float green, float blue) {
            visualization_msgs::msg::Marker marker;
            marker.header.frame_id = "world";
            marker.ns = "embedded_world_coordinate_axes";
            marker.id = id;
            marker.type = visualization_msgs::msg::Marker::ARROW;
            marker.action = visualization_msgs::msg::Marker::ADD;
            geometry_msgs::msg::Point start;
            marker.points = {start, end};
            marker.scale.x = 0.012;
            marker.scale.y = 0.030;
            marker.scale.z = 0.040;
            marker.color.r = red;
            marker.color.g = green;
            marker.color.b = blue;
            marker.color.a = 1.0;
            marker.frame_locked = true;
            return marker;
          };

        geometry_msgs::msg::Point x_end;
        x_end.x = 0.65;
        geometry_msgs::msg::Point y_end;
        y_end.y = 0.65;
        geometry_msgs::msg::Point z_end;
        z_end.z = 0.65;

        array.markers.push_back(make_arrow(0, x_end, 1.0F, 0.0F, 0.0F));
        array.markers.push_back(make_arrow(1, y_end, 0.0F, 1.0F, 0.0F));
        array.markers.push_back(make_arrow(2, z_end, 0.0F, 0.35F, 1.0F));

        const auto make_label = [](
          int id, const geometry_msgs::msg::Point & position,
          const std::string & label, float red, float green, float blue) {
            visualization_msgs::msg::Marker marker;
            marker.header.frame_id = "world";
            marker.ns = "embedded_world_coordinate_axes_labels";
            marker.id = id;
            marker.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
            marker.action = visualization_msgs::msg::Marker::ADD;
            marker.pose.position = position;
            marker.pose.orientation.w = 1.0;
            marker.scale.z = 0.075;
            marker.color.r = red;
            marker.color.g = green;
            marker.color.b = blue;
            marker.color.a = 1.0;
            marker.text = label;
            marker.frame_locked = true;
            return marker;
          };

        geometry_msgs::msg::Point x_label;
        x_label.x = 0.72;
        x_label.z = 0.025;
        geometry_msgs::msg::Point y_label;
        y_label.y = 0.72;
        y_label.z = 0.025;
        geometry_msgs::msg::Point z_label;
        z_label.z = 0.72;

        array.markers.push_back(make_label(0, x_label, "X", 1.0F, 0.2F, 0.2F));
        array.markers.push_back(make_label(1, y_label, "Y", 0.2F, 1.0F, 0.2F));
        array.markers.push_back(make_label(2, z_label, "Z", 0.3F, 0.55F, 1.0F));

        world_axes_publisher_->publish(array);
      });
    world_axes_timer_->start();

    RCLCPP_INFO(
      node->get_logger(),
      "Publishing persistent embedded World Coordinate Axes on /openarmx_embedded_world_axes in frame world.");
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

    auto * topic = display->subProp("Marker Topic");
    if (topic == nullptr) {
      topic = display->subProp("Topic");
    }
    if (topic == nullptr) {
      throw std::runtime_error(
              "RViz MarkerArray display has no Topic property: " +
              display_name.toStdString());
    }

    // RosTopicProperty stores the selected topic in its nested Value property.
    auto * topic_value = topic->subProp("Value");
    if (topic_value != nullptr) {
      topic_value->setValue(topic_name);
    } else {
      topic->setValue(topic_name);
    }

    // Re-enable after setting the topic so the display creates its ROS subscription.
    display->setEnabled(false);
    display->setEnabled(true);

    RCLCPP_INFO(
      rclcpp::get_logger("openarmx_rviz_renderpanel"),
      "Created enabled MarkerArray display: %s on %s (property value: %s)",
      display_name.toStdString().c_str(),
      topic_name.toStdString().c_str(),
      topic_value != nullptr ?
      topic_value->getValue().toString().toStdString().c_str() :
      topic->getValue().toString().toStdString().c_str());
  }

  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr world_axes_publisher_;
  QTimer * world_axes_timer_{nullptr};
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
